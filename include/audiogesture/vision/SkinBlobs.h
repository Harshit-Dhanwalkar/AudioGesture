#pragma once
// Pure, camera-free pieces of skin-colour tracker's per-frame logic, pulled out of
// SkinHandTracker.cpp so they can be unit tested directly against synthetic masks and points
// instead of only through a live camera.

#include <utility>
#include <vector>

#include <opencv2/core.hpp>

// Up to `maxBlobs` largest contours in `mask` whose area is at least `minAreaFrac` of mask's
// total area, as (area, centroid-in-pixels) pairs sorted by area descending
// Centroid is ontour's image-moment centroid
std::vector<std::pair<double, cv::Point2f>> findSkinBlobs(const cv::Mat &mask, double minAreaFrac,
                                                          int maxBlobs = 2);

struct HandAssignment {
  int left = -1;  // Index into this frame's blob list, or -1 if no blob is left hand
  int right = -1; // Smae for right hand
};

// Which of this frame's (at most 2) blob centroids is left hand and which is right, given where
// each hand was last seen (if anywhere). Two blobs with no history fall back to screen position
// (smaller x = left, mirrored-preview convention used everywhere else in app); with history, blobs
// are matched to whichever hand they are closer to, so a frame where blob *area* ranking flips (a
// hand opening/closing can do this) or hands briefly cross does not flip which hand is which. One
// blob matches to whichever hand was tracked (or is nearer, if both were); other hand is reported
// absent for this frame rather than guessed at
HandAssignment assignBlobsToHands(const std::vector<cv::Point2f> &blobs, bool haveLeft,
                                  cv::Point2f prevLeft, bool haveRight, cv::Point2f prevRight);
