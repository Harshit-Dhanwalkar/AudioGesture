#pragma once
#include <array>
#include <chrono>
#include <memory>
#include <opencv2/core.hpp>
#include <opencv2/core/mat.hpp>
#include <opencv2/core/types.hpp>
// #include <opencv2/objdetect.hpp>
#include <opencv2/opencv.hpp>
#include <opencv2/videoio.hpp>
#include <vector>

#include "audiogesture/vision/OneEuroFilter.h"

namespace cv {
class CascadeClassifier;
}

constexpr int kNumLandmarks = 21; // MediaPipe hand model: 0 wrist, 1-4 thumb, 5-8 index,
                                  // 9-12 middle, 13-16 ring, 17-20 pinky

// Hand positions normalized to [0,1] (x right, y DOWN), image is mirrored so "left" is user's left
// hand as seen on screen
struct Hand {
  bool valid = false;
  float x = 0.5f; // Palm centre x-co-ordinate
  float y = 0.5f; // Palm centre y-co-ordinate

  // Filled only by landmark tracker (HandTracker.h):
  bool hasSkeleton = false;
  float score = 0.f;                           // Landmark-model "hand present" confidence, 0..1
  std::array<cv::Point2f, kNumLandmarks> lm{}; // Normalized image coords (smoothed)
  cv::Point2f roiCenter{0.f, 0.f};             // Tracking ROI, in pixels (debug overlay)
  float roiSize = 0.f;
  float roiAngle = 0.f;
};

struct HandState {
  Hand left, right;
  float aspect = 4.f / 3.f; // Frame width/height, needed for a true Euclidean distance
};

// Anything that can turn camera frames into HandState: swap implementations freely
class IHandSource {
public:
  virtual ~IHandSource() = default;
  virtual bool poll(HandState &out) = 0;    // false = camera/stream ended
  virtual const cv::Mat &frame() const = 0; // Frame to show as the preview
};

// Simple skin-colour + contour tracker (YCrCb threshold, face masked out via Haar cascade if
// found)
// Fallback when the ONNX models aren't available; poor in low light
class SkinHandTracker : public IHandSource {
public:
  explicit SkinHandTracker(int camIndex = 0, int w = 640, int h = 480);
  ~SkinHandTracker() override;
  bool isOpen() const { return cap_.isOpened(); }
  bool poll(HandState &out) override;
  const cv::Mat &frame() const override { return frame_; } // mirrored frame with debug contours

private:
  cv::VideoCapture cap_;
  cv::Mat frame_;
  cv::Mat mask_;
  std::unique_ptr<cv::CascadeClassifier> face_;
  bool haveFace_ = false;
  std::vector<cv::Rect> faces_;
  int frameNo_ = 0;

  // Identity continuity (assignBlobsToHands) and per-slot temporal smoothing (OneEuroFilter): raw
  // blob centroids are noisy frame to frame, especially for a thresholding tracker in imperfect
  // light
  bool haveLeft_ = false;
  bool haveRight_ = false;
  // pixels, pre-smoothing
  cv::Point2f prevLeft_{0.f, 0.f};
  cv::Point2f prevRight_{0.f, 0.f};
  OneEuroFilter leftX_, leftY_, rightX_, rightY_;
  std::chrono::steady_clock::time_point lastT_{};
  bool haveLastT_ = false;
};
