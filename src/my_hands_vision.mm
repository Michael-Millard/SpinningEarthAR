// Apple Vision hand-pose backend for HandTracker (macOS only).
// OpenCV headers must come before Apple headers to avoid macro clashes.
#include <my_hands.hpp>

#import <Foundation/Foundation.h>
#import <CoreVideo/CoreVideo.h>
#import <Vision/Vision.h>

namespace {
// Joints below this confidence are ignored
const float kMinJointConfidence = 0.3f;
// EMA factor for the palm point (higher = snappier, lower = smoother)
const float kPalmSmoothingAlpha = 0.5f;
}

struct HandTracker::Impl {
    VNDetectHumanHandPoseRequest* request = nil;
    cv::Mat bgra;               // reused conversion buffer
    bool hasSmoothed = false;
    cv::Point2f smoothedPalm;
    cv::Rect2f smoothedRoi;
};

HandTracker::HandTracker() : impl_(new Impl) {}

HandTracker::~HandTracker() {
    delete impl_;
}

bool HandTracker::load(const std::string& /*detectorOnnxPath*/,
                       int /*detectorInput*/,
                       bool applySmoothing,
                       std::string& err) {
    @autoreleasepool {
        impl_->request = [[VNDetectHumanHandPoseRequest alloc] init];
        if (impl_->request == nil) {
            err = "Could not create VNDetectHumanHandPoseRequest";
            return false;
        }
        // The globe follows a single hand
        impl_->request.maximumHandCount = 1;
    }
    applySmoothing_ = applySmoothing;
    std::cout << "Hand tracking backend: Apple Vision hand-pose" << std::endl;
    return true;
}

void HandTracker::preferGpu() {
    // Vision chooses CPU/GPU/Neural Engine itself
}

std::vector<HandResult> HandTracker::infer(const cv::Mat& frameBGR) {
    std::vector<HandResult> hands;
    if (frameBGR.empty() || impl_->request == nil) {
        return hands;
    }

    const int width = frameBGR.cols;
    const int height = frameBGR.rows;

    @autoreleasepool {
        // Vision wants a 4-channel pixel buffer; wrap the converted frame without copying
        switch (frameBGR.channels()) {
            case 4: impl_->bgra = frameBGR; break;
            case 1: cv::cvtColor(frameBGR, impl_->bgra, cv::COLOR_GRAY2BGRA); break;
            default: cv::cvtColor(frameBGR, impl_->bgra, cv::COLOR_BGR2BGRA); break;
        }

        CVPixelBufferRef pixelBuffer = nullptr;
        CVReturn status = CVPixelBufferCreateWithBytes(
            kCFAllocatorDefault, width, height, kCVPixelFormatType_32BGRA,
            impl_->bgra.data, impl_->bgra.step, nullptr, nullptr, nullptr, &pixelBuffer);
        if (status != kCVReturnSuccess || pixelBuffer == nullptr) {
            std::cerr << "Vision: could not wrap frame in a pixel buffer (" << status << ")" << std::endl;
            return hands;
        }

        VNImageRequestHandler* handler =
            [[VNImageRequestHandler alloc] initWithCVPixelBuffer:pixelBuffer options:@{}];
        NSError* error = nil;
        BOOL ok = [handler performRequests:@[impl_->request] error:&error];
        CVPixelBufferRelease(pixelBuffer);
        if (!ok) {
            std::cerr << "Vision: hand-pose request failed: "
                      << (error ? error.localizedDescription.UTF8String : "unknown error") << std::endl;
            return hands;
        }

        for (VNHumanHandPoseObservation* observation in impl_->request.results) {
            NSDictionary<VNHumanHandPoseObservationJointName, VNRecognizedPoint*>* joints =
                [observation recognizedPointsForJointsGroupName:VNHumanHandPoseObservationJointsGroupNameAll
                                                          error:nil];
            if (joints == nil) continue;

            // Vision points are normalised with the origin at the bottom-left
            auto toImage = [&](VNRecognizedPoint* p) {
                return cv::Point2f(static_cast<float>(p.location.x) * width,
                                   (1.0f - static_cast<float>(p.location.y)) * height);
            };

            // Bounding box over every confident joint
            float minX = FLT_MAX, minY = FLT_MAX, maxX = -FLT_MAX, maxY = -FLT_MAX;
            int confidentJoints = 0;
            for (VNRecognizedPoint* p in joints.allValues) {
                if (p.confidence < kMinJointConfidence) continue;
                cv::Point2f pt = toImage(p);
                minX = std::min(minX, pt.x); maxX = std::max(maxX, pt.x);
                minY = std::min(minY, pt.y); maxY = std::max(maxY, pt.y);
                ++confidentJoints;
            }
            if (confidentJoints == 0) continue;

            // Palm centre: mean of the wrist and the four finger knuckles (MCP joints)
            NSArray<VNHumanHandPoseObservationJointName>* palmJoints = @[
                VNHumanHandPoseObservationJointNameWrist,
                VNHumanHandPoseObservationJointNameIndexMCP,
                VNHumanHandPoseObservationJointNameMiddleMCP,
                VNHumanHandPoseObservationJointNameRingMCP,
                VNHumanHandPoseObservationJointNameLittleMCP,
            ];
            cv::Point2f palmSum(0.0f, 0.0f);
            int palmCount = 0;
            for (VNHumanHandPoseObservationJointName name in palmJoints) {
                VNRecognizedPoint* p = joints[name];
                if (p == nil || p.confidence < kMinJointConfidence) continue;
                palmSum += toImage(p);
                ++palmCount;
            }

            HandResult hand;
            cv::Rect2f roi(minX, minY, maxX - minX, maxY - minY);
            // Fall back to the box centre if the palm joints are hidden
            cv::Point2f palm = palmCount >= 2
                ? cv::Point2f(palmSum.x / palmCount, palmSum.y / palmCount)
                : cv::Point2f(roi.x + roi.width * 0.5f, roi.y + roi.height * 0.5f);

            if (applySmoothing_) {
                if (impl_->hasSmoothed) {
                    const float a = kPalmSmoothingAlpha;
                    palm = a * palm + (1.0f - a) * impl_->smoothedPalm;
                    roi = cv::Rect2f(a * roi.x + (1.0f - a) * impl_->smoothedRoi.x,
                                     a * roi.y + (1.0f - a) * impl_->smoothedRoi.y,
                                     a * roi.width + (1.0f - a) * impl_->smoothedRoi.width,
                                     a * roi.height + (1.0f - a) * impl_->smoothedRoi.height);
                }
                impl_->smoothedPalm = palm;
                impl_->smoothedRoi = roi;
                impl_->hasSmoothed = true;
            }

            hand.roi = cv::Rect(roi) & cv::Rect(0, 0, width, height);
            hand.score = observation.confidence;
            hand.palm = palm;
            hands.push_back(hand);
        }
    }

    // Start smoothing afresh when the hand reappears
    if (hands.empty()) {
        impl_->hasSmoothed = false;
    }

    return hands;
}
