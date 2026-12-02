#include <glad/glad.h>
#include <GLFW/glfw3.h>

#include <my_shader.hpp>
#include <my_model.hpp>
#include <my_camera.hpp>
#include <my_webcam.hpp>
#include <my_hands.hpp>
#include <my_cli.hpp>
#include <my_bg_quad.hpp>
#include <my_scene.hpp>
#include <my_recorder.hpp>
#include <my_earth_scene.hpp>
#include <my_christmas_scene.hpp>

#include <iostream>
#include <memory>
#include <random>
#define _USE_MATH_DEFINES
#include <math.h>

#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/type_ptr.hpp>
#include <opencv2/videoio.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

// Callback function declarations
void frameBufferSizeCallback(GLFWwindow* window, int width, int height);
void processUserInput(GLFWwindow* window);

// Global params for callback functions.
// These hold the framebuffer size in pixels, which differs from the window size
// on HiDPI/Retina displays and changes when the window is resized.
int screenWidth;
int screenHeight;

int setupGLFW(GLFWwindow** window, int msaaSamples) {
    // glfw init and configure
    glfwInit();
    glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 3);
    glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 3);
    glfwWindowHint(GLFW_OPENGL_PROFILE, GLFW_OPENGL_CORE_PROFILE);
#ifdef __APPLE__
    // macOS only provides core profiles as forward-compatible contexts
    glfwWindowHint(GLFW_OPENGL_FORWARD_COMPAT, GL_TRUE);
#endif
    glfwWindowHint(GLFW_DECORATED, GLFW_TRUE); 
    // Anti-aliasing: each pixel keeps several coverage samples, which smooths edges
    glfwWindowHint(GLFW_SAMPLES, msaaSamples > 1 ? msaaSamples : 0);

    // glfw window creation
    GLFWwindow* glfw_window = glfwCreateWindow(
        screenWidth,
        screenHeight,
        "Globe",
        nullptr,  // windowed (no monitor for fullscreen)
        nullptr
    );
    if (glfw_window == NULL) {
        std::cout << "Failed to create GLFW window" << std::endl;
        glfwTerminate();
        return -1;
    }
    glfwMakeContextCurrent(glfw_window);

    // Callback functions
    glfwSetFramebufferSizeCallback(glfw_window, frameBufferSizeCallback);

    // Show cursor, for debugging
    glfwSetInputMode(glfw_window, GLFW_CURSOR, GLFW_CURSOR_NORMAL);

    // Load all OpenGL function pointers with GLAD
    if (!gladLoadGLLoader((GLADloadproc)glfwGetProcAddress)) {
        std::cout << "Failed to initialize GLAD" << std::endl;
        return -1;
    }
    *window = glfw_window;

    // Configure global OpenGL state
    glEnable(GL_DEPTH_TEST);    // Depth-testing
    glDepthFunc(GL_LESS);       // Smaller value as "closer" for depth-testing
    glEnable(GL_CULL_FACE);     // Cull back faces to reduce fragment work
    if (msaaSamples > 1) {
        glEnable(GL_MULTISAMPLE);
    }
    glCullFace(GL_BACK);    
    glFrontFace(GL_CCW);

    // Initialize viewport to current framebuffer size
    int fbw = 0, fbh = 0;
    glfwGetFramebufferSize(glfw_window, &fbw, &fbh);
    if (fbw > 0 && fbh > 0) {
        glViewport(0, 0, fbw, fbh);
        screenWidth = static_cast<unsigned int>(fbw);
        screenHeight = static_cast<unsigned int>(fbh);
    }
    return 0;
}

// Inputs: view, proj (glm::mat4), winW, winH, palmWinPx (window pixels, origin top-left), planeDist d
glm::vec3 screenToWorldOnPlane(glm::mat4 view, glm::mat4 proj,
                               int winW, int winH,
                               glm::vec2 palmWinPx, float planeDist) {
    glm::ivec4 viewport(0, 0, winW, winH);

    // glm::unProject expects origin at bottom-left: flip Y
    glm::vec3 winNear(palmWinPx.x, float(winH) - palmWinPx.y, 0.0f);
    glm::vec3 winFar (palmWinPx.x, float(winH) - palmWinPx.y, 1.0f);

    glm::vec3 pNear = glm::unProject(winNear, view, proj, viewport);
    glm::vec3 pFar  = glm::unProject(winFar,  view, proj, viewport);
    glm::vec3 dir   = glm::normalize(pFar - pNear);

    // Camera world pose and forward
    glm::mat4 invV = glm::inverse(view);
    glm::vec3 camPos = glm::vec3(invV[3]);
    glm::vec3 camFwd = glm::normalize(glm::vec3(invV * glm::vec4(0, 0, -1, 0))); // -Z in view space

    // Plane: point at camPos + d*camFwd, normal = camFwd
    glm::vec3 planePoint = camPos + camFwd * planeDist;
    float denom = glm::dot(dir, camFwd);
    if (fabs(denom) < 1e-6f) return pNear; // nearly parallel; fallback

    float t = glm::dot(planePoint - pNear, camFwd) / denom;
    return pNear + t * dir;
}

int main(int argc, char** argv) {
    // Parse CLI arguments
    CLIOptions options = parseCli(argc, argv);
    if (options.show_help) {
        printHelp(argv[0]);
        return 0;
    }

    // Set global params
    screenWidth = options.screenWidth;
    screenHeight = options.screenHeight;

    // Webcam frame size. Kept separate from screenWidth/screenHeight, which
    // setupGLFW overwrites with the framebuffer size.
    const int videoWidth = static_cast<int>(options.screenWidth);
    const int videoHeight = static_cast<int>(options.screenHeight);

    // Window
    GLFWwindow* window = nullptr;
    if (setupGLFW(&window, options.msaaSamples) != 0) {
        std::cerr << "Failed to setup GLFW. Exiting.\n";
        return -1;
    }

    // Scene to draw over the webcam feed
    std::unique_ptr<Scene> scene;
    if (options.scene == "earth") {
        scene = std::make_unique<EarthScene>(options);
    } else if (options.scene == "christmas") {
        scene = std::make_unique<ChristmasScene>(options);
    } else {
        std::cerr << "Unknown scene '" << options.scene << "' (expected 'earth' or 'christmas')" << std::endl;
        return -1;
    }
    std::cout << "Scene: " << scene->name() << std::endl;

    // Virtual camera
    Camera camera;
    camera.setPosition(options.initPosition);
    camera.setMouseSensitivity(options.mouseSensitivity);
    camera.setCameraMovementSpeed(options.cameraSpeed);
    camera.setZoom(options.cameraZoom);
    camera.setFixedHeightCamera(false, options.initPosition.y);
    camera.setZoomEnabled(false);

    // Webcam (For device name, run: $ v4l2-ctl --list-devices) and hand tracker.
    // Both are skipped with --no_camera, which leaves the scene on a plain background.
    std::unique_ptr<MyWebcam> webcam;
    std::unique_ptr<HandTracker> handTracker;
    cv::Mat currentFrame;
    std::string errMsg;
    cv::Mat stillFrame;     // --camera_image_path: stands in for the webcam
    if (!options.cameraImagePath.empty()) {
        cv::Mat image = cv::imread(options.cameraImagePath, cv::IMREAD_COLOR);
        if (image.empty()) {
            std::cerr << "Could not read --camera_image_path " << options.cameraImagePath << std::endl;
            return -1;
        }
        cv::resize(image, stillFrame, cv::Size(videoWidth, videoHeight), 0, 0, cv::INTER_AREA);
    } else if (!options.noCamera) {
        webcam = std::make_unique<MyWebcam>(options.webcamName, options.deviceName, videoWidth, videoHeight, options.fps);
        if (webcam->readFrame(currentFrame, errMsg) != 0) {
            std::cerr << "Warning: " << errMsg << " (continuing; will retry each frame)" << std::endl;
            currentFrame.release();
        }

        handTracker = std::make_unique<HandTracker>();
        std::string handErr;
        if (!handTracker->load(options.onnxModelPath, options.onnxInputSize, options.applySmoothing, handErr)) {
            std::cerr << "HandTracker load failed: " << handErr << std::endl;
            return -1;
        }
        // Prefer GPU if available; else fall back to default
        handTracker->preferGpu();
    }

    // Background Quad
    BackgroundQuad bgQuad(options.bgVertexShaderPath, options.bgFragmentShaderPath);
    bgQuad.initialize();

    // Video recording, toggled with the 'r' key
    Recorder recorder(options.recordDir, static_cast<double>(options.fps > 0 ? options.fps : 30));
    const char* kWindowTitle = "Globe";
    bool recordKeyWasDown = false;
    bool wantRecording = options.recordOnStart;

    // Render loop
    FrameContext frame;
    float prevFrame = static_cast<float>(glfwGetTime());
    const float startTime = prevFrame;
    cv::Point2i prevPalmPos(videoWidth / 2, videoHeight / 2);
    while (!glfwWindowShouldClose(window))
    {
        // Clear screen colour and buffers (the clear colour only shows with --no_camera)
        glClearColor(0.05f, 0.07f, 0.13f, 1.0f);
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);

        // Per-frame time logic
        float currentTime = static_cast<float>(glfwGetTime());
        frame.deltaTime = currentTime - prevFrame;
        frame.elapsedTime += frame.deltaTime;
        prevFrame = currentTime;
        if (options.fixedTime >= 0.0f) {
            // Frozen clock: every frame is the same moment, so a snapshot can be repeated exactly
            frame.deltaTime = 0.0f;
            frame.elapsedTime = options.fixedTime;
        }

        // Process user input
        processUserInput(window);

        // Grab a webcam frame and run the hand tracker on it
        std::vector<HandResult> hands;
        if (webcam && webcam->readFrame(currentFrame, errMsg) == 0) {
            hands = handTracker->infer(currentFrame);
        } else if (!stillFrame.empty()) {
            currentFrame = stillFrame;
        }
        frame.cameraFrame = currentFrame.empty() ? nullptr : &currentFrame;

        // Update webcam texture
        bgQuad.updateTexture(currentFrame);

        // Render background quad
        bgQuad.render(scene->backgroundTint(), scene->backgroundSaturation());

        // Virtual camera matrices
        frame.view = camera.getViewMatrix();
        frame.projection = glm::perspective(glm::radians(camera.zoom_),
            static_cast<float>(screenWidth) / static_cast<float>(screenHeight),
            0.1f, 1000.0f);
        frame.viewPos = camera.position_;

        // Move the scene's anchor to the detected palm
        if (!hands.empty()) {
            // Only do one hand for now: highest confidence score
            HandResult bestHand = hands[0];
            for (const auto& hr : hands) {
                if (hr.score > bestHand.score) {
                    bestHand = hr;
                }
            }

            // Check if plausible match (nearby to previous palm, starting in centre of frame)
            cv::Point2i handPalmPos(cvRound(bestHand.palm.x), cvRound(bestHand.palm.y));
            float distToPrevPalm = cv::norm(handPalmPos - prevPalmPos);
            if (distToPrevPalm < 100.0f) {
                if (handPalmPos.x >= 0 && handPalmPos.y >= 0 && handPalmPos.x < currentFrame.cols && handPalmPos.y < currentFrame.rows) {
                    glm::vec2 palmVideoPx(bestHand.palm.x, bestHand.palm.y);
                    glm::ivec2 winSize(screenWidth, screenHeight);
                    // The webcam frame is stretched over the whole framebuffer: scale video px to framebuffer px
                    glm::vec2 palmWinPx(palmVideoPx.x * winSize.x / static_cast<float>(currentFrame.cols),
                                        palmVideoPx.y * winSize.y / static_cast<float>(currentFrame.rows));
                    frame.anchorPos = screenToWorldOnPlane(frame.view, frame.projection, winSize.x, winSize.y, palmWinPx, options.initPosition.z);
                }
                prevPalmPos = handPalmPos;
            }
        }

        scene->render(frame);

        // Development aid: save one frame to disk and quit
        if (!options.snapshotPath.empty() && currentTime - startTime >= options.snapshotAfter) {
            cv::Mat pixels(screenHeight, screenWidth, CV_8UC3);
            glPixelStorei(GL_PACK_ALIGNMENT, 1);
            glReadPixels(0, 0, screenWidth, screenHeight, GL_BGR, GL_UNSIGNED_BYTE, pixels.data);
            cv::flip(pixels, pixels, 0);    // OpenGL rows run bottom-to-top
            if (cv::imwrite(options.snapshotPath, pixels)) {
                std::cout << "Saved snapshot to " << options.snapshotPath << std::endl;
            } else {
                std::cerr << "Could not write snapshot to " << options.snapshotPath << std::endl;
            }
            glfwSetWindowShouldClose(window, true);
        }

        // 'r' starts and stops recording (acting once per press, not while held down)
        const bool recordKeyDown = glfwGetKey(window, GLFW_KEY_R) == GLFW_PRESS;
        if (recordKeyDown && !recordKeyWasDown) {
            wantRecording = !recorder.isRecording();
        }
        recordKeyWasDown = recordKeyDown;
        if (wantRecording && !recorder.isRecording()) {
            if (!recorder.start(screenWidth, screenHeight, glfwGetTime())) {
                wantRecording = false;
            }
            glfwSetWindowTitle(window, recorder.isRecording() ? "Globe - recording (press r to stop)" : kWindowTitle);
        } else if (!wantRecording && recorder.isRecording()) {
            recorder.stop();
            glfwSetWindowTitle(window, kWindowTitle);
        }
        recorder.capture(screenWidth, screenHeight, glfwGetTime());

        // Swap buffers and poll events
        glfwSwapBuffers(window);
        glfwPollEvents();
    }

    // Clean up and exit (finishing the video file if one is still being recorded)
    recorder.stop();
    glfwDestroyWindow(window);
    glfwTerminate();
    return 0;
}

// Process keyboard inputs
void processUserInput(GLFWwindow* window) {
    // Escape or 'x' to exit
    if (glfwGetKey(window, GLFW_KEY_ESCAPE) == GLFW_PRESS) {
        glfwSetWindowShouldClose(window, true);
    } else if (glfwGetKey(window, GLFW_KEY_X) == GLFW_PRESS) {
        glfwSetWindowShouldClose(window, true);
    }
}

// Window size change callback
void frameBufferSizeCallback(GLFWwindow* window, int width, int height) {
    // Prevent zero dimension viewport
    if (width == 0 || height == 0) {
        return;
    }
    // Ensure viewport matches new window dimensions
    glViewport(0, 0, width, height);

    // Adjust screen width and height params that set the aspect ratio in the projection matrix
    screenWidth = width;
    screenHeight = height;
}