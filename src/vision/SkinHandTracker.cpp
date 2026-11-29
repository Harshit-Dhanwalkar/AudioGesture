#include "audiogesture/vision/GestureTracker.h"
#include "audiogesture/vision/SkinBlobs.h"

#include <algorithm>
#include <chrono>
#include <iostream>
#include <opencv2/core.hpp>
#include <opencv2/core/mat.hpp>
#include <opencv2/core/types.hpp>
#include <opencv2/imgproc.hpp>
// #include <opencv2/objdetect.hpp>
#include <opencv2/xobjdetect.hpp>
#include <string>

SkinHandTracker::SkinHandTracker(int camIndex, int w, int h)
    : cap_(camIndex), face_(std::make_unique<cv::CascadeClassifier>()) {
  cap_.set(cv::CAP_PROP_FRAME_WIDTH, w);
  cap_.set(cv::CAP_PROP_FRAME_HEIGHT, h);
  for (const char *p : {"haarcascade_frontalface_default.xml",
                        "/usr/share/opencv4/haarcascades/haarcascade_frontalface_default.xml",
                        "/usr/share/opencv/haarcascades/haarcascade_frontalface_default.xml"}) {
    if (face_->load(p)) {
      haveFace_ = true;
      break;
    }
  }
}

SkinHandTracker::~SkinHandTracker() = default;

bool SkinHandTracker::poll(HandState &out) {
  cv::Mat raw;
  if (!cap_.read(raw) || raw.empty()) {
    return false;
  }

  // Frame-rate-independent smoothing needs real elapsed time, same pattern as
  // CameraHandSource::poll() uses for neural tracker
  const auto now = std::chrono::steady_clock::now();
  double dt = 1.0 / 30.0;
  if (haveLastT_) {
    dt = std::chrono::duration<double>(now - lastT_).count();
  }
  lastT_ = now;
  haveLastT_ = true;
  dt = std::clamp(dt, 1e-3, 0.25);

  // Mirror so moving user's right hand moves right on screen
  cv::flip(raw, frame_, 1);

  // Skin segmentation in YCrCb (more lighting-robust than RGB)
  cv::Mat ycrcb;
  cv::cvtColor(frame_, ycrcb, cv::COLOR_BGR2YCrCb);
  cv::inRange(ycrcb, cv::Scalar(0, 133, 77), cv::Scalar(255, 173, 127), mask_);

  // Remove face (and neck) so only two hands remain
  if (haveFace_ && (frameNo_++ % 10 == 0)) {
    cv::Mat gray;
    cv::cvtColor(frame_, gray, cv::COLOR_BGR2GRAY);
    face_->detectMultiScale(gray, faces_, 1.2, 5, 0, cv::Size(80, 80));
  }

  const cv::Rect bounds(0, 0, frame_.cols, frame_.rows);
  for (const auto &f : faces_) {
    cv::Rect r(f.x - f.width * 3 / 10, f.y - f.height * 4 / 10, f.width * 16 / 10,
               f.height * 26 / 10);
    cv::rectangle(mask_, r & bounds, cv::Scalar(0), cv::FILLED);
  }

  // Clean up mask
  cv::medianBlur(mask_, mask_, 5);
  cv::Mat k = cv::getStructuringElement(cv::MORPH_ELLIPSE, {7, 7});
  cv::morphologyEx(mask_, mask_, cv::MORPH_OPEN, k);
  cv::dilate(mask_, mask_, k);

  // Contour/centroid extraction itself lives in SkinBlobs.{h,cpp} so it's unit-testable without
  // a camera; here we just also draw debug overlay for anything big enough to qualify
  std::vector<std::vector<cv::Point>> contoursForOverlay;
  cv::findContours(mask_, contoursForOverlay, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
  const double minArea = 0.005 * frame_.cols * frame_.rows;
  for (const auto &c : contoursForOverlay) {
    if (cv::contourArea(c) >= minArea) {
      cv::polylines(frame_, c, true, cv::Scalar(0, 255, 0), 1);
    }
  }

  const auto blobsWithArea = findSkinBlobs(mask_, 0.005, 2);
  std::vector<cv::Point2f> blobs;
  blobs.reserve(blobsWithArea.size());
  for (const auto &ba : blobsWithArea) {
    blobs.push_back(ba.second);
  }

  // Which blob (if any) is which hand: matched to whichever hand it was last seen nearest to, not
  // just re-sorted by area/x each frame, so area fluctuation or hands briefly crossing doesn't flip
  // left/right
  const HandAssignment assign =
      assignBlobsToHands(blobs, haveLeft_, prevLeft_, haveRight_, prevRight_);

  out = HandState{};
  out.aspect = float(frame_.cols) / float(frame_.rows);
  const bool nowLeft = assign.left >= 0;
  const bool nowRight = assign.right >= 0;

  // A slot that just (re)acquired a hand after not having one resets its filters, so smoothing
  // doesn't drag new position toward wherever stale history left off (same reasoning as neural
  // tracker resetting a track's filters when it starts a new track)
  if (nowLeft) {
    const cv::Point2f p = blobs[size_t(assign.left)];
    if (!haveLeft_) {
      leftX_.reset();
      leftY_.reset();
    }

    const float sx = leftX_(p.x, float(dt));
    const float sy = leftY_(p.y, float(dt));
    out.left.valid = true;
    out.left.x = sx / frame_.cols;
    out.left.y = sy / frame_.rows;
    prevLeft_ = p; // Identity matching next frame uses raw centroid, not smoothed one
  }
  haveLeft_ = nowLeft;

  if (nowRight) {
    const cv::Point2f p = blobs[size_t(assign.right)];
    if (!haveRight_) {
      rightX_.reset();
      rightY_.reset();
    }
    const float sx = rightX_(p.x, float(dt));
    const float sy = rightY_(p.y, float(dt));
    out.right.valid = true;
    out.right.x = sx / frame_.cols;
    out.right.y = sy / frame_.rows;
    prevRight_ = p;
  }
  haveRight_ = nowRight;

  return true;
}
