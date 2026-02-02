#ifndef SHARED_MEMORY_H
#define SHARED_MEMORY_H

#include <semaphore.h>

// Shared memory structure for bounding box data
struct BoundingBoxData {
    int x;           // Top-left x coordinate
    int y;           // Top-left y coordinate
    int width;       // Box width
    int height;      // Box height
    int frame_num;   // Frame number
    bool valid;      // Whether detection is valid
    char timestamp[32]; // Timestamp string
};

// Shared memory name constants
#define SHM_NAME "/person_detection_shm"
#define SEM_NAME "/person_detection_sem"
#define SHM_SIZE sizeof(BoundingBoxData)

#endif // SHARED_MEMORY_H
