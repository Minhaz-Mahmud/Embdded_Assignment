#!/usr/bin/env python3
"""
Synchronized version: Python waits for C++ signal for EACH frame before advancing
This keeps both videos in perfect sync
"""

import cv2
import numpy as np
import mmap
import struct
import posix_ipc
import time
import sys

class BoundingBoxReader:
    def __init__(self):
        self.shm_name = "/person_detection_shm"
        self.sem_name = "/person_detection_sem"
        self.shm = None
        self.semaphore = None
        self.mapfile = None
        
    def initialize_shared_memory(self):
        """Initialize shared memory and semaphore"""
        try:
            self.shm = posix_ipc.SharedMemory(self.shm_name)
            self.mapfile = mmap.mmap(self.shm.fd, self.shm.size)
            self.semaphore = posix_ipc.Semaphore(self.sem_name)
            print("✓ Connected to C++ program via shared memory")
            return True
        except posix_ipc.ExistentialError:
            print("✗ Shared memory doesn't exist. Start C++ program first!")
            return False
        except Exception as e:
            print(f"✗ Error: {e}")
            return False
    
    def read_bounding_box(self):
        """Read bounding box data from shared memory"""
        if self.mapfile is None:
            return None
        
        try:
            self.mapfile.seek(0)
            data = self.mapfile.read(5 * 4 + 1 + 32)
            
            x, y, width, height, frame_num = struct.unpack('5i', data[:20])
            valid = struct.unpack('?', data[20:21])[0]
            timestamp = data[21:53].decode('utf-8').rstrip('\x00')
            
            if valid:
                return {
                    'x': x,
                    'y': y,
                    'width': width,
                    'height': height,
                    'frame_num': frame_num,
                    'timestamp': timestamp
                }
            return None
        except Exception as e:
            return None
    
    def wait_for_frame_signal(self, timeout=10.0):
        """Wait for C++ to signal it processed a frame"""
        try:
            self.semaphore.acquire(timeout=timeout)
            return True
        except posix_ipc.BusyError:
            return False
        except Exception as e:
            print(f"Error waiting: {e}")
            return False
    
    def play_synchronized(self, video_path, output_path=None):
        """Play video synchronized with C++ frame-by-frame"""
        cap = cv2.VideoCapture(video_path)
        
        if not cap.isOpened():
            print(f"Error opening video: {video_path}")
            return
        
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        # Setup video writer if needed
        out = None
        if output_path:
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
            print(f"✓ Saving output to: {output_path}")
        
        print(f"\n🎬 Video: {width}x{height} @ {fps} FPS ({total_frames} frames)")
        print("📡 Synchronized mode: Python waits for C++ signal for each frame")
        print("⚠️  IMPORTANT: Both C++ and Python must process the SAME video file")
        print("Press ESC to exit\n")
        
        frame_count = 0
        detection_count = 0
        
        while True:
            # Read next frame from video
            ret, frame = cap.read()
            if not ret:
                print("\n✓ Reached end of video")
                break
            
            frame_count += 1
            box_data = None
            
            # Wait for C++ to process this frame and send signal
            print(f"Frame {frame_count:4d}: Waiting for C++...", end='', flush=True)
            
            if self.wait_for_frame_signal(timeout=10.0):
                # C++ sent a signal - read the detection data
                box_data = self.read_bounding_box()
                
                if box_data and box_data['frame_num'] == frame_count:
                    detection_count += 1
                    print(f" ✓ Person detected at ({box_data['x']}, {box_data['y']}, "
                          f"{box_data['width']}x{box_data['height']})")
                elif box_data:
                    print(f" ⚠️  Frame mismatch! Expected {frame_count}, got {box_data['frame_num']}")
                else:
                    print(f" ✓ No detection")
            else:
                print(f" ⏱️  Timeout - C++ might be finished or stuck")
                # Continue anyway to not hang
            
            # Draw bounding box if we have detection for this frame
            if box_data and box_data['frame_num'] == frame_count:
                x, y, w, h = box_data['x'], box_data['y'], box_data['width'], box_data['height']
                
                # Draw YELLOW rectangle (as specified)
                cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 255), 3)
                
                # Add label
                label = f"Person {detection_count}"
                cv2.putText(frame, label, (x, y - 10),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
                
                # Add timestamp
                cv2.putText(frame, box_data['timestamp'], (10, height - 50),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2)
            
            # Add frame info
            info = f"Frame: {frame_count}/{total_frames}"
            cv2.putText(frame, info, (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            
            # Add detection counter
            det_info = f"Detections: {detection_count}"
            cv2.putText(frame, det_info, (10, 60),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            
            # Display frame
            cv2.imshow('Python - Synchronized Playback', frame)
            
            # Save to output if specified
            if out:
                out.write(frame)
            
            # Check for ESC key
            key = cv2.waitKey(1)
            if key == 27:
                print("\n\n⏸️  Stopped by user")
                break
        
        # Cleanup
        cap.release()
        if out:
            out.release()
            print(f"\n✓ Output saved to: {output_path}")
        cv2.destroyAllWindows()
        
        print(f"\n📊 Summary:")
        print(f"   Total frames: {frame_count}")
        print(f"   Detections: {detection_count}")
        print(f"   Detection rate: {detection_count/frame_count*100:.1f}%")
    
    def cleanup(self):
        """Cleanup resources"""
        if self.mapfile:
            self.mapfile.close()
        if self.shm:
            self.shm.close_fd()
        if self.semaphore:
            self.semaphore.close()

def main():
    if len(sys.argv) < 2:
        print("Usage: python3 box_drawer_sync.py <video_path> [output_path]")
        print("\nThis version waits for C++ signal for EACH frame")
        print("Run C++ program FIRST, then run this Python program")
        return
    
    video_path = sys.argv[1]
    output_path = sys.argv[2] if len(sys.argv) > 2 else None
    
    reader = BoundingBoxReader()
    
    if not reader.initialize_shared_memory():
        print("\n💡 Start the C++ program first:")
        print("   ./person_detector video.mp4 deploy.prototxt mobilenet.caffemodel")
        return
    
    try:
        reader.play_synchronized(video_path, output_path)
    finally:
        reader.cleanup()

if __name__ == "__main__":
    main()

