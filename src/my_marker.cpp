#include <my_marker.hpp>

#include <cmath>
#include <iostream>
#include <map>
#include <set>
#include <stdexcept>
#include <vector>

#include <glm/gtc/quaternion.hpp>
#include <opencv2/core/version.hpp>

// The ArUco detector moved into OpenCV's objdetect module in 4.7, and the pose solver
// moved from calib3d to the geometry module in 5.0.
#if CV_VERSION_MAJOR >= 5 || (CV_VERSION_MAJOR == 4 && CV_VERSION_MINOR >= 7)
#define MY_HAVE_ARUCO 1
#include <opencv2/objdetect/aruco_detector.hpp>
#if CV_VERSION_MAJOR >= 5
#include <opencv2/geometry.hpp>
#else
#include <opencv2/calib3d.hpp>
#endif
#else
#define MY_HAVE_ARUCO 0
#endif

#if MY_HAVE_ARUCO

namespace {

cv::aruco::Dictionary dictionaryByName(const std::string& name) {
    static const std::map<std::string, cv::aruco::PredefinedDictionaryType> known = {
        {"4x4_50", cv::aruco::DICT_4X4_50},   {"4x4_100", cv::aruco::DICT_4X4_100},
        {"4x4_250", cv::aruco::DICT_4X4_250}, {"4x4_1000", cv::aruco::DICT_4X4_1000},
        {"5x5_50", cv::aruco::DICT_5X5_50},   {"5x5_100", cv::aruco::DICT_5X5_100},
        {"5x5_250", cv::aruco::DICT_5X5_250}, {"5x5_1000", cv::aruco::DICT_5X5_1000},
        {"6x6_50", cv::aruco::DICT_6X6_50},   {"6x6_100", cv::aruco::DICT_6X6_100},
        {"6x6_250", cv::aruco::DICT_6X6_250}, {"6x6_1000", cv::aruco::DICT_6X6_1000},
        {"7x7_50", cv::aruco::DICT_7X7_50},   {"7x7_100", cv::aruco::DICT_7X7_100},
        {"7x7_250", cv::aruco::DICT_7X7_250}, {"7x7_1000", cv::aruco::DICT_7X7_1000},
        {"original", cv::aruco::DICT_ARUCO_ORIGINAL},
    };
    auto found = known.find(name);
    if (found == known.end()) {
        throw std::runtime_error("Unknown ArUco dictionary '" + name + "' (expected e.g. 6x6_250)");
    }
    return cv::aruco::getPredefinedDictionary(found->second);
}

struct Pose {
    glm::quat rotation{1.0f, 0.0f, 0.0f, 0.0f};
    glm::vec3 translation{0.0f};
};

// OpenCV pose (marker -> camera, with the camera looking down +z and y pointing down)
Pose toPose(const cv::Vec3d& rvec, const cv::Vec3d& tvec) {
    cv::Matx33d r;
    cv::Rodrigues(rvec, r);
    glm::mat3 rotation;     // glm matrices are indexed [column][row]
    for (int row = 0; row < 3; ++row) {
        for (int col = 0; col < 3; ++col) {
            rotation[col][row] = static_cast<float>(r(row, col));
        }
    }
    return {glm::quat_cast(rotation), glm::vec3(tvec[0], tvec[1], tvec[2])};
}

float angleBetween(const glm::quat& a, const glm::quat& b) {
    const float d = std::min(1.0f, std::fabs(glm::dot(a, b)));
    return 2.0f * std::acos(d);
}

} // namespace

struct MarkerTracker::Impl {
    cv::aruco::ArucoDetector detector;
    std::vector<cv::Point3f> objectPoints;  // marker corners in marker space
    Pose pose;                              // smoothed, in OpenCV camera space
    bool havePose = false;
    bool visible = false;                   // found in the latest frame
    float sinceSeen = 0.0f;
    std::set<int> otherIdsReported;
};

MarkerTracker::MarkerTracker(const MarkerSettings& settings)
    : impl_(std::make_unique<Impl>()), settings_(settings) {
    cv::aruco::DetectorParameters params;
    params.cornerRefinementMethod = cv::aruco::CORNER_REFINE_SUBPIX;
    impl_->detector = cv::aruco::ArucoDetector(dictionaryByName(settings.dictionary), params);

    // Corner order matches the detector's: top-left, top-right, bottom-right, bottom-left.
    // SOLVEPNP_IPPE_SQUARE requires exactly this layout.
    const float h = settings.sideMetres * 0.5f;
    impl_->objectPoints = {{-h, h, 0.0f}, {h, h, 0.0f}, {h, -h, 0.0f}, {-h, -h, 0.0f}};
}

MarkerTracker::~MarkerTracker() = default;

bool MarkerTracker::available() { return true; }

bool MarkerTracker::update(const cv::Mat& frame, float deltaTime) {
    Impl& s = *impl_;
    if (frame.empty()) {
        return false;
    }
    frameSize_ = frame.size();

    std::vector<std::vector<cv::Point2f>> corners;
    std::vector<int> ids;
    s.detector.detectMarkers(frame, corners, ids);

    int index = -1;
    for (size_t i = 0; i < ids.size(); ++i) {
        if (ids[i] == settings_.id) {
            index = static_cast<int>(i);
        } else if (s.otherIdsReported.insert(ids[i]).second) {
            std::cout << "Marker tracker: saw marker ID " << ids[i] << ", but following ID "
                      << settings_.id << " (set marker.id in the scene config)" << std::endl;
        }
    }

    bool solved = false;
    Pose measured;
    if (index >= 0) {
        // Pinhole camera with square pixels and no lens distortion, from the field of view
        const double focal = 0.5 * frame.cols / std::tan(glm::radians(settings_.cameraFovDeg) * 0.5);
        const cv::Matx33d cameraMatrix(focal, 0.0, frame.cols * 0.5,
                                       0.0, focal, frame.rows * 0.5,
                                       0.0, 0.0, 1.0);
        std::vector<cv::Vec3d> rvecs, tvecs;
        std::vector<double> errors;
        const int count = cv::solvePnPGeneric(s.objectPoints, corners[index], cameraMatrix, cv::noArray(),
            rvecs, tvecs, false, cv::SOLVEPNP_IPPE_SQUARE, cv::noArray(), cv::noArray(), errors);
        if (count > 0) {
            measured = toPose(rvecs[0], tvecs[0]);
            // A flat square seen nearly head-on has two poses that fit almost equally well,
            // tilted opposite ways. When the fit can't tell them apart, stay with the one
            // nearer the current pose so the village doesn't flip back and forth.
            if (count > 1 && s.havePose && errors.size() > 1 && errors[1] < errors[0] * 2.0 + 0.5) {
                const Pose other = toPose(rvecs[1], tvecs[1]);
                if (angleBetween(other.rotation, s.pose.rotation) < angleBetween(measured.rotation, s.pose.rotation)) {
                    measured = other;
                }
            }
            solved = true;
        }
    }

    if (solved) {
        if (!s.visible) {
            std::cout << "Marker tracker: found marker " << settings_.id << ", "
                      << measured.translation.z << " m from the camera" << std::endl;
        }
        const bool fresh = !s.havePose || s.sinceSeen > settings_.holdSeconds;
        if (fresh || settings_.smoothingSeconds <= 0.0f) {
            s.pose = measured;
        } else {
            const float blend = 1.0f - std::exp(-deltaTime / settings_.smoothingSeconds);
            s.pose.translation = glm::mix(s.pose.translation, measured.translation, blend);
            s.pose.rotation = glm::normalize(glm::slerp(s.pose.rotation, measured.rotation, blend));
        }
        s.havePose = true;
        s.visible = true;
        s.sinceSeen = 0.0f;
    } else {
        if (s.visible) {
            std::cout << "Marker tracker: lost marker " << settings_.id << std::endl;
        }
        s.visible = false;
        s.sinceSeen += deltaTime;
    }

    if (!s.havePose || s.sinceSeen > settings_.holdSeconds) {
        return false;
    }

    // OpenCV's camera looks down +z with y down; OpenGL's looks down -z with y up
    glm::mat4 cvView = glm::mat4_cast(s.pose.rotation);
    cvView[3] = glm::vec4(s.pose.translation, 1.0f);
    glm::mat4 flip(1.0f);
    flip[1][1] = -1.0f;
    flip[2][2] = -1.0f;
    view_ = flip * cvView;
    return true;
}

glm::mat4 MarkerTracker::projection(float nearPlane, float farPlane) const {
    // Same pinhole model as update(): the principal point is the centre of the frame, so
    // this is a symmetric frustum with the webcam's field of view and aspect ratio.
    const float w = static_cast<float>(std::max(frameSize_.width, 1));
    const float h = static_cast<float>(std::max(frameSize_.height, 1));
    const float focal = 0.5f * w / std::tan(glm::radians(settings_.cameraFovDeg) * 0.5f);

    glm::mat4 p(0.0f);
    p[0][0] = 2.0f * focal / w;
    p[1][1] = 2.0f * focal / h;
    p[2][2] = -(farPlane + nearPlane) / (farPlane - nearPlane);
    p[2][3] = -1.0f;
    p[3][2] = -2.0f * farPlane * nearPlane / (farPlane - nearPlane);
    return p;
}

#else // !MY_HAVE_ARUCO

struct MarkerTracker::Impl {};

MarkerTracker::MarkerTracker(const MarkerSettings& settings)
    : impl_(std::make_unique<Impl>()), settings_(settings) {}
MarkerTracker::~MarkerTracker() = default;
bool MarkerTracker::available() { return false; }
bool MarkerTracker::update(const cv::Mat&, float) { return false; }
glm::mat4 MarkerTracker::projection(float, float) const { return glm::mat4(1.0f); }

#endif // MY_HAVE_ARUCO
