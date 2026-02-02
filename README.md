# Person Detection Project

A real time person detection system using YOLOv4 that processes video files to detect people and displays bounding boxes around detected individuals. The system uses POSIX shared memory for synchronized communication between the detection engine and visualization component.

## Installation and Setup

### Step 1: Clone the Repository

```bash
cd ~
git clone https://github.com/Minhaz-Mahmud/Embdded_Assignment.git person_detection_project
cd person_detection_project
```

**Purpose**: Downloads the project source code to your home directory and navigates into the project folder.

### Step 2: Install System Dependencies

```bash
sudo apt install -y build-essential libopencv-dev python3-pip
```

**Purpose**: Installs the C++ compiler, OpenCV libraries required for video processing and computer vision, and Python package manager.

### Step 3: Install Python Dependencies

```bash
pip3 install opencv-python numpy posix_ipc --break-system-packages
```

**Purpose**: Installs Python libraries for video handling (opencv-python), numerical operations (numpy), and inter-process communication (posix_ipc). The `--break-system-packages` flag is required on newer Ubuntu systems.

### Step 4: Download YOLO Model Files

```bash
wget https://raw.githubusercontent.com/AlexeyAB/darknet/master/cfg/yolov4.cfg
wget https://github.com/AlexeyAB/darknet/releases/download/darknet_yolo_v3_optimal/yolov4.weights
```

**Purpose**: Downloads the YOLOv4 neural network configuration and pre-trained weights necessary for person detection.

### Step 5: Build the Project

```bash
cp Makefile_YOLO Makefile
make
```

**Purpose**: Copies the YOLO-specific makefile and compiles the C++ detection application into an executable.

## Running the Application

The system requires two terminal windows running simultaneously.

### Terminal 1: Start the Person Detector

```bash
./person_detector_yolo video.mp4 yolov4.cfg yolov4.weights
```

**Purpose**: Launches the detection engine that processes the video and writes detection data to shared memory.

### Terminal 2: Start the Visualization

```bash
python3 box_drawer_sync.py video.mp4
```

**Purpose**: Launches the visualization component that reads detection data from shared memory and displays bounding boxes on the video.
