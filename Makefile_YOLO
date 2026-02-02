# Makefile for Person Detection System (YOLO Version)

CXX = g++
CXXFLAGS = -std=c++11 -Wall
OPENCV_FLAGS = `pkg-config --cflags --libs opencv4`
LIBS = -lpthread -lrt

TARGET_YOLO = person_detector_yolo
TARGET_MOBILENET = person_detector
SOURCES_YOLO = person_detector_yolo.cpp
SOURCES_MOBILENET = person_detector.cpp
HEADERS = shared_memory.h

# Default target builds YOLO version
all: $(TARGET_YOLO)

# Build YOLO version
$(TARGET_YOLO): $(SOURCES_YOLO) $(HEADERS)
	$(CXX) $(CXXFLAGS) $(SOURCES_YOLO) -o $(TARGET_YOLO) $(OPENCV_FLAGS) $(LIBS)
	@echo ""
	@echo "✓ YOLO version built successfully!"
	@echo ""

# Build MobileNet version
mobilenet: $(SOURCES_MOBILENET) $(HEADERS)
	$(CXX) $(CXXFLAGS) $(SOURCES_MOBILENET) -o $(TARGET_MOBILENET) $(OPENCV_FLAGS) $(LIBS)
	@echo ""
	@echo "✓ MobileNet version built successfully!"
	@echo ""

# Build both versions
both: $(TARGET_YOLO) mobilenet

clean:
	rm -f $(TARGET_YOLO) $(TARGET_MOBILENET)
	rm -f /dev/shm/person_detection_shm
	rm -f /dev/shm/sem.person_detection_sem
	@echo "Cleaned build files and shared memory"

# Download YOLO model files
download-yolo:
	@echo "Downloading YOLOv4 model files..."
	@echo "This may take a few minutes (weights file is ~250MB)"
	@echo ""
	wget -nc https://raw.githubusercontent.com/AlexeyAB/darknet/master/cfg/yolov4.cfg
	wget -nc https://github.com/AlexeyAB/darknet/releases/download/darknet_yolo_v3_optimal/yolov4.weights
	@echo ""
	@echo "✓ YOLO model files downloaded!"

# Download MobileNet model files
download-mobilenet:
	@echo "Downloading MobileNet SSD model files..."
	wget -nc https://raw.githubusercontent.com/chuanqi305/MobileNet-SSD/master/deploy.prototxt
	wget -nc https://github.com/chuanqi305/MobileNet-SSD/raw/master/mobilenet_iter_73000.caffemodel -O mobilenet.caffemodel
	@echo ""
	@echo "✓ MobileNet model files downloaded!"

install-python-deps:
	pip3 install opencv-python numpy posix_ipc --break-system-packages

# Run YOLO version
run-yolo: $(TARGET_YOLO)
	./$(TARGET_YOLO) video.mp4 yolov4.cfg yolov4.weights

# Run MobileNet version
run-mobilenet: $(TARGET_MOBILENET)
	./$(TARGET_MOBILENET) video.mp4 deploy.prototxt mobilenet.caffemodel

run-python:
	python3 box_drawer_sync.py video.mp4

help:
	@echo "Available targets:"
	@echo "  make                     - Build YOLO version (default)"
	@echo "  make mobilenet           - Build MobileNet version"
	@echo "  make both                - Build both versions"
	@echo "  make clean               - Remove built files and shared memory"
	@echo "  make download-yolo       - Download YOLOv4 model files"
	@echo "  make download-mobilenet  - Download MobileNet model files"
	@echo "  make install-python-deps - Install Python dependencies"
	@echo "  make run-yolo            - Run YOLO detector"
	@echo "  make run-mobilenet       - Run MobileNet detector"
	@echo "  make run-python          - Run Python box drawer"

.PHONY: all mobilenet both clean download-yolo download-mobilenet install-python-deps run-yolo run-mobilenet run-python help
