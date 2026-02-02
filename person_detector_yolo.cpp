#include <opencv2/opencv.hpp>
#include <opencv2/dnn.hpp>
#include <iostream>
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
#include <semaphore.h>
#include <cstring>
#include <ctime>
#include "shared_memory.h"

using namespace cv;
using namespace cv::dnn;
using namespace std;

class PersonDetectorYOLO {
private:
    Net net;
    vector<string> classNames;
    BoundingBoxData* sharedData;
    sem_t* semaphore;
    int shm_fd;
    
public:
    PersonDetectorYOLO() : sharedData(nullptr), semaphore(nullptr), shm_fd(-1) {
        // Load COCO class names (person is class 0)
        classNames = {"person", "bicycle", "car", "motorbike", "aeroplane", "bus", "train", "truck", "boat",
                     "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat",
                     "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack",
                     "umbrella", "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball",
                     "kite", "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket",
                     "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
                     "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair",
                     "sofa", "pottedplant", "bed", "diningtable", "toilet", "tvmonitor", "laptop", "mouse",
                     "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink", "refrigerator",
                     "book", "clock", "vase", "scissors", "teddy bear", "hair drier", "toothbrush"};
    }
    
    bool initializeSharedMemory() {
        // Create shared memory object
        shm_fd = shm_open(SHM_NAME, O_CREAT | O_RDWR, 0666);
        if (shm_fd == -1) {
            cerr << "Failed to create shared memory" << endl;
            return false;
        }
        
        // Set the size of shared memory
        if (ftruncate(shm_fd, SHM_SIZE) == -1) {
            cerr << "Failed to set shared memory size" << endl;
            return false;
        }
        
        // Map shared memory
        sharedData = (BoundingBoxData*)mmap(NULL, SHM_SIZE,
                                            PROT_READ | PROT_WRITE,
                                            MAP_SHARED, shm_fd, 0);
        if (sharedData == MAP_FAILED) {
            cerr << "Failed to map shared memory" << endl;
            return false;
        }
        
        // Initialize semaphore
        sem_unlink(SEM_NAME); // Remove if exists
        semaphore = sem_open(SEM_NAME, O_CREAT, 0666, 0);
        if (semaphore == SEM_FAILED) {
            cerr << "Failed to create semaphore" << endl;
            return false;
        }
        
        // Initialize shared data
        memset(sharedData, 0, sizeof(BoundingBoxData));
        
        cout << "Shared memory and semaphore initialized successfully" << endl;
        return true;
    }
    
    bool loadModel(const string& cfg, const string& weights) {
        try {
            cout << "Loading YOLO model..." << endl;
            net = readNetFromDarknet(cfg, weights);
            
            if (net.empty()) {
                cerr << "Failed to load YOLO network" << endl;
                return false;
            }
            
            // Set backend and target for better performance
            net.setPreferableBackend(DNN_BACKEND_OPENCV);
            net.setPreferableTarget(DNN_TARGET_CPU);
            
            cout << "YOLO model loaded successfully" << endl;
            return true;
        } catch (const Exception& e) {
            cerr << "Error loading YOLO model: " << e.what() << endl;
            return false;
        }
    }
    
    void detectPerson(Mat& frame, int frameNum) {
        // Create blob from image
        Mat blob = blobFromImage(frame, 1/255.0, Size(416, 416), Scalar(0,0,0), true, false);
        
        net.setInput(blob);
        
        // Get output layer names
        vector<String> outNames = net.getUnconnectedOutLayersNames();
        
        // Forward pass
        vector<Mat> outs;
        net.forward(outs, outNames);
        
        // Process detections
        vector<int> classIds;
        vector<float> confidences;
        vector<Rect> boxes;
        
        float confThreshold = 0.5;  // Confidence threshold
        float nmsThreshold = 0.4;   // Non-maximum suppression threshold
        
        for (size_t i = 0; i < outs.size(); ++i) {
            float* data = (float*)outs[i].data;
            for (int j = 0; j < outs[i].rows; ++j, data += outs[i].cols) {
                Mat scores = outs[i].row(j).colRange(5, outs[i].cols);
                Point classIdPoint;
                double confidence;
                minMaxLoc(scores, 0, &confidence, 0, &classIdPoint);
                
                if (confidence > confThreshold) {
                    int classId = classIdPoint.x;
                    
                    // Only detect persons (class 0 in COCO)
                    if (classId == 0) {
                        int centerX = (int)(data[0] * frame.cols);
                        int centerY = (int)(data[1] * frame.rows);
                        int width = (int)(data[2] * frame.cols);
                        int height = (int)(data[3] * frame.rows);
                        int left = centerX - width / 2;
                        int top = centerY - height / 2;
                        
                        classIds.push_back(classId);
                        confidences.push_back((float)confidence);
                        boxes.push_back(Rect(left, top, width, height));
                    }
                }
            }
        }
        
        // Non-maximum suppression to remove overlapping boxes
        vector<int> indices;
        NMSBoxes(boxes, confidences, confThreshold, nmsThreshold, indices);
        
        bool personDetected = false;
        
        if (!indices.empty()) {
            // Get the detection with highest confidence
            int idx = indices[0];
            Rect box = boxes[idx];
            float conf = confidences[idx];
            
            personDetected = true;
            
            // Draw yellow rectangle
            rectangle(frame, box, Scalar(0, 255, 255), 2);
            
            // Add label
            string label = "Person: " + to_string((int)(conf * 100)) + "%";
            int baseLine;
            Size labelSize = getTextSize(label, FONT_HERSHEY_SIMPLEX, 0.5, 1, &baseLine);
            
            rectangle(frame, Point(box.x, box.y - labelSize.height - 10),
                     Point(box.x + labelSize.width, box.y), Scalar(0, 255, 255), FILLED);
            putText(frame, label, Point(box.x, box.y - 5),
                   FONT_HERSHEY_SIMPLEX, 0.5, Scalar(0, 0, 0), 1);
            
            // Save to shared memory
            saveToSharedMemory(box.x, box.y, box.width, box.height, frameNum, true);
            
            cout << "Person detected at frame " << frameNum 
                 << " - Box: (" << box.x << "," << box.y << "," << box.width << "," << box.height << ")"
                 << " Confidence: " << (int)(conf * 100) << "%" << endl;
        } else {
            // No detection - still signal Python with invalid data
            saveToSharedMemory(0, 0, 0, 0, frameNum, false);
        }
    }
    
    void saveToSharedMemory(int x, int y, int w, int h, int frameNum, bool valid = true) {
        if (sharedData == nullptr) return;
        
        sharedData->x = x;
        sharedData->y = y;
        sharedData->width = w;
        sharedData->height = h;
        sharedData->frame_num = frameNum;
        sharedData->valid = valid;
        
        // Add timestamp
        time_t now = time(nullptr);
        strftime(sharedData->timestamp, sizeof(sharedData->timestamp),
                "%Y-%m-%d %H:%M:%S", localtime(&now));
        
        // Signal the Python process for EVERY frame
        sem_post(semaphore);
        if (valid) {
            cout << "Signal sent to Python process (detection)" << endl;
        }
    }
    
    void processVideo(const string& videoPath) {
        VideoCapture cap(videoPath);
        if (!cap.isOpened()) {
            cerr << "Error opening video file" << endl;
            return;
        }
        
        int totalFrames = (int)cap.get(CAP_PROP_FRAME_COUNT);
        int fps = (int)cap.get(CAP_PROP_FPS);
        
        cout << "Processing video with YOLO..." << endl;
        cout << "Total frames: " << totalFrames << ", FPS: " << fps << endl;
        
        Mat frame;
        int frameNum = 0;
        
        while (cap.read(frame)) {
            frameNum++;
            
            cout << "\n=== Processing frame " << frameNum << "/" << totalFrames << " ===" << endl;
            
            detectPerson(frame, frameNum);
            
            // Add frame counter to display
            string frameInfo = "Frame: " + to_string(frameNum) + "/" + to_string(totalFrames);
            putText(frame, frameInfo, Point(10, 30),
                   FONT_HERSHEY_SIMPLEX, 0.7, Scalar(0, 255, 255), 2);
            
            imshow("YOLO Person Detection (C++)", frame);
            
            if (waitKey(1) == 27) break; // ESC to exit
        }
        
        cap.release();
        destroyAllWindows();
        
        cout << "\nVideo processing completed!" << endl;
        cout << "Total frames processed: " << frameNum << endl;
    }
    
    void cleanup() {
        if (sharedData != nullptr) {
            munmap(sharedData, SHM_SIZE);
        }
        if (shm_fd != -1) {
            close(shm_fd);
        }
        if (semaphore != nullptr) {
            sem_close(semaphore);
        }
        cout << "Cleanup completed" << endl;
    }
    
    ~PersonDetectorYOLO() {
        cleanup();
    }
};

int main(int argc, char** argv) {
    if (argc < 3) {
        cout << "Usage: " << argv[0] << " <video_path> <yolov4.cfg> <yolov4.weights>" << endl;
        cout << "Example: " << argv[0] << " video.mp4 yolov4.cfg yolov4.weights" << endl;
        return -1;
    }
    
    PersonDetectorYOLO detector;
    
    if (!detector.initializeSharedMemory()) {
        cerr << "Failed to initialize shared memory" << endl;
        return -1;
    }
    
    if (!detector.loadModel(argv[2], argv[3])) {
        cerr << "Failed to load YOLO model" << endl;
        return -1;
    }
    
    detector.processVideo(argv[1]);
    
    return 0;
}
