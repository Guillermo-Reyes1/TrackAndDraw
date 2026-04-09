import cv2 as cv
import time

CAPTURE_WINDOW = "Camera"
TRACKER_WINDOW = "Webcam Tracker"
ROI_WINDOW = "Select Object to Track"


def main():
    cap = cv.VideoCapture(0)

    if not cap.isOpened():
        print("Couldn't open webcam.")
        return

    frame = captureFirstFrame(cap)
    if frame is None:
        return

    bbox = selectObject(frame)
    if bbox is None:
        cap.release()
        cv.destroyAllWindows()
        return

    tracker = cv.TrackerCSRT_create()
    tracker.init(frame, bbox)
    trackObject(cap, tracker)

    cap.release()
    cv.destroyAllWindows()


def captureFirstFrame(cap):
    while True:
        ret, frame = cap.read()
        frame = cv.flip(frame, 1)  # Mirror the frame

        if not ret:
            print("Could not read frame.")
            cap.release()
            cv.destroyAllWindows()
            return None

        cv.putText(frame, "Press SPACE to capture", (20, 40),
                   cv.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv.imshow(CAPTURE_WINDOW, frame)

        key = cv.waitKey(1) & 0xFF
        if key == 32:
            cv.destroyWindow(CAPTURE_WINDOW)
            return frame.copy()
        if key == ord("q"):
            cap.release()
            cv.destroyAllWindows()
            return None

def selectObject(frame):
    instruction_frame = frame.copy()
    cv.putText(instruction_frame, "Drag a box around the object, then press ENTER or SPACE", (20, 40),
               cv.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

    bbox = cv.selectROI(ROI_WINDOW, instruction_frame, fromCenter=False, showCrosshair=True)
    cv.destroyWindow(ROI_WINDOW)

    if bbox == (0, 0, 0, 0):
        print("No object selected.")
        return None

    return bbox


def trackObject(cap, tracker):
    points = []
    while True:
        ret, frame = cap.read()
        frame = cv.flip(frame, 1)

        if not ret:
            break

        success, bbox = tracker.update(frame)

        if success:
            x, y, w, h = [int(v) for v in bbox]
            cv.rectangle(frame, (x, y), (x + w, y + h), (255, 189, 243), 2)
            status_text = "Tracking"
            status_color = (0, 255, 0)

            cx = x + w // 2 # Track the center of the bounding box
            cy = y + h // 2

            points.append((cx,cy)) # Store the center point for trajectory visualization
            cv.circle(frame, (cx,cy), 5, (0, 255, 0), -1)

            for i in range(1, len(points)):
                cv.line(frame, points[i-1], points[i], (0,0,0), 10) # Connect subsequent points to visualize trajectory

        else:
            status_text = "Lost"
            status_color = (0, 0, 255)
            time.sleep(3)
            break
            
        cv.putText(frame, status_text, (20, 40),
                   cv.FONT_HERSHEY_SIMPLEX, 1, status_color, 2)
        cv.putText(frame, "Press q to quit", (20, 80),
                   cv.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv.imshow(TRACKER_WINDOW, frame)

        if cv.waitKey(1) & 0xFF == ord("q"):
            break
        elif cv.waitKey(1) & 0xFF == ord("c"):
            points.clear()


if __name__ == "__main__":
    main()