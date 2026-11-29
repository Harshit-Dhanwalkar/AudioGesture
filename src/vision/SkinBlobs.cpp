#include "audiogesture/vision/SkinBlobs.h"

#include <algorithm>
#include <cmath>

#include <opencv2/imgproc.hpp>

std::vector<std::pair<double, cv::Point2f>> findSkinBlobs(const cv::Mat &mask, double minAreaFrac,
                                                          int maxBlobs) {
  std::vector<std::vector<cv::Point>> contours;
  cv::findContours(mask, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);

  const double minArea = minAreaFrac * mask.cols * mask.rows;
  std::vector<std::pair<double, cv::Point2f>> blobs;
  for (const auto &c : contours) {
    const double a = cv::contourArea(c);
    if (a < minArea) {
      continue;
    }

    const cv::Moments m = cv::moments(c);
    if (m.m00 <= 0) {
      continue;
    }

    blobs.push_back({a, {float(m.m10 / m.m00), float(m.m01 / m.m00)}});
  }

  std::sort(blobs.begin(), blobs.end(), [](auto &a, auto &b) { return a.first > b.first; });
  if (int(blobs.size()) > maxBlobs) {
    blobs.resize(maxBlobs);
  }

  return blobs;
}

namespace {
double dist2(cv::Point2f a, cv::Point2f b) {
  const double dx = a.x - b.x, dy = a.y - b.y;
  return dx * dx + dy * dy;
}
} // namespace

HandAssignment assignBlobsToHands(const std::vector<cv::Point2f> &blobs, bool haveLeft,
                                  cv::Point2f prevLeft, bool haveRight, cv::Point2f prevRight) {
  HandAssignment out;

  if (blobs.empty()) {
    return out;
  }

  if (blobs.size() == 1) {
    // One blob: keep it on whichever hand it was already tracking. With no history at all, fall
    // back to legacy convention (a lone hand drives pitch + direction via right slot)
    // With both hands previously tracked, hand it to whichever was nearer, so losing one hand
    // doesn't yank remaining one over to other slot
    if (haveLeft && haveRight) {
      if (dist2(blobs[0], prevLeft) <= dist2(blobs[0], prevRight)) {
        out.left = 0;
      } else {
        out.right = 0;
      }
    } else if (haveLeft) {
      out.left = 0;
    } else {
      out.right = 0; // haveRight, or cold start: legacy default
    }

    return out;
  }

  // Two blobs.
  if (!haveLeft && !haveRight) {
    // Cold start / both hands just reacquired: screen position is all we have. Mirrored
    // preview convention: smaller x = left
    if (blobs[0].x <= blobs[1].x) {
      out.left = 0;
      out.right = 1;
    } else {
      out.left = 1;
      out.right = 0;
    }

    return out;
  }

  if (haveLeft && haveRight) {
    // Pick whichever of two possible pairings keeps each blob closest to its own hand's last
    // position, so a frame where a hand's blob happens to come out larger (changing old area-sort
    // order) or hands briefly cross does not swap which hand is which.
    const double straight = dist2(blobs[0], prevLeft) + dist2(blobs[1], prevRight);
    const double crossed = dist2(blobs[1], prevLeft) + dist2(blobs[0], prevRight);
    if (straight <= crossed) {
      out.left = 0;
      out.right = 1;
    } else {
      out.left = 1;
      out.right = 0;
    }

    return out;
  }

  // Exactly one hand was being tracked and a second blob has appeared (other hand entering frame)
  // Match tracked hand to whichever blob is nearer, new blob takes empty slot
  if (haveLeft) {
    const int nearer = dist2(blobs[0], prevLeft) <= dist2(blobs[1], prevLeft) ? 0 : 1;
    out.left = nearer;
    out.right = 1 - nearer;
  } else {
    const int nearer = dist2(blobs[0], prevRight) <= dist2(blobs[1], prevRight) ? 0 : 1;
    out.right = nearer;
    out.left = 1 - nearer;
  }

  return out;
}
