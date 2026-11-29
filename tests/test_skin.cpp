// Skin-colour fallback tracker: pure-logic pieces (blob extraction, left/right identity
// assignment) tested directly against synthetic masks and points, without a camera.
#include "audiogesture/vision/SkinBlobs.h"
#include "check.h"

#include <opencv2/imgproc.hpp>

namespace {
cv::Mat maskWithCircles(int w, int h, std::vector<std::pair<cv::Point, int>> circles) {
  cv::Mat m = cv::Mat::zeros(h, w, CV_8UC1);
  for (const auto &c : circles) {
    cv::circle(m, c.first, c.second, cv::Scalar(255), cv::FILLED);
  }
  return m;
}
} // namespace

int main() {
  // findSkinBlobs: two well-separated discs both found, sorted by area descending, and a tiny
  // speck below area threshold is ignored
  {
    const cv::Mat m = maskWithCircles(320, 240, {{{80, 120}, 30}, {{240, 120}, 20}, {{10, 10}, 2}});
    const auto blobs = findSkinBlobs(m, 0.005, 2);
    CHECK(blobs.size() == 2);
    CHECK(blobs[0].first > blobs[1].first); // bigger disc first
    CHECK_NEAR(blobs[0].second.x, 80.0, 2.0);
    CHECK_NEAR(blobs[0].second.y, 120.0, 2.0);
    CHECK_NEAR(blobs[1].second.x, 240.0, 2.0);
  }

  // findSkinBlobs: caps at maxBlobs even when more qualify, keeping largest
  {
    const cv::Mat m =
        maskWithCircles(320, 240, {{{40, 40}, 25}, {{160, 40}, 22}, {{280, 40}, 19}});
    const auto blobs = findSkinBlobs(m, 0.001, 2);
    CHECK(blobs.size() == 2);
  }

  // findSkinBlobs: an all-black mask yields nothing.
  {
    const cv::Mat m = cv::Mat::zeros(240, 320, CV_8UC1);
    CHECK(findSkinBlobs(m, 0.005, 2).empty());
  }

  // assignBlobsToHands: cold start, two blobs -> smaller x is left (mirrored-preview
  // convention), regardless of which one findSkinBlobs ranked first by area.
  {
    const std::vector<cv::Point2f> blobs = {{300.f, 50.f}, {50.f, 50.f}}; // index 0 = right-ish
    const HandAssignment a = assignBlobsToHands(blobs, false, {}, false, {});
    CHECK(a.left == 1);
    CHECK(a.right == 0);
  }

  // assignBlobsToHands: with history, blobs are matched to nearest previous hand even when a
  // naive area/x re-sort would have swapped them (hands have crossed, or left hand's blob
  // now happens to be larger one)
  {
    const std::vector<cv::Point2f> blobs = {{200.f, 50.f}, {60.f, 50.f}};
    // Previously: left was near x=50, right was near x=210 -- hands have nearly swapped x order
    // but each should still match to its own prior position.
    const HandAssignment a =
        assignBlobsToHands(blobs, true, {50.f, 50.f}, true, {210.f, 50.f});
    CHECK(a.left == 1);  // blob at x=60, nearest to prevLeft (50)
    CHECK(a.right == 0); // blob at x=200, nearest to prevRight (210)
  }

  // assignBlobsToHands: one blob, both hands previously tracked -> goes to whichever is nearer,
  // the other hand is reported absent rather than guessed at.
  {
    const std::vector<cv::Point2f> blobs = {{55.f, 50.f}};
    const HandAssignment a =
        assignBlobsToHands(blobs, true, {50.f, 50.f}, true, {300.f, 50.f});
    CHECK(a.left == 0);
    CHECK(a.right == -1);
  }

  // assignBlobsToHands: one blob, only right was tracked before -> stays right (continuity),
  // even with no left history to compare against.
  {
    const std::vector<cv::Point2f> blobs = {{400.f, 50.f}};
    const HandAssignment a = assignBlobsToHands(blobs, false, {}, true, {380.f, 50.f});
    CHECK(a.right == 0);
    CHECK(a.left == -1);
  }

  // assignBlobsToHands: one blob, no history at all -> legacy default (lone hand = right).
  {
    const std::vector<cv::Point2f> blobs = {{160.f, 50.f}};
    const HandAssignment a = assignBlobsToHands(blobs, false, {}, false, {});
    CHECK(a.right == 0);
    CHECK(a.left == -1);
  }

  // assignBlobsToHands: no blobs -> nothing assigned.
  {
    const HandAssignment a = assignBlobsToHands({}, true, {1.f, 1.f}, true, {2.f, 2.f});
    CHECK(a.left == -1);
    CHECK(a.right == -1);
  }

  // assignBlobsToHands: two blobs, only left was tracked before (right hand newly entering
  // frame) -> the tracked hand sticks to its nearer match, the new blob fills the empty slot.
  {
    const std::vector<cv::Point2f> blobs = {{60.f, 50.f}, {250.f, 50.f}};
    const HandAssignment a = assignBlobsToHands(blobs, true, {55.f, 50.f}, false, {});
    CHECK(a.left == 0);
    CHECK(a.right == 1);
  }

  TEST_MAIN_END();
}
