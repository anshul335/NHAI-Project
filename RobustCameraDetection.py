import cv2
import time
import threading
from config import CAMERA_SOURCE, RECONNECT_DELAY_SEC, FRAME_READ_SLEEP_SEC, QUIT_KEY

class RobustCameraStream:
    def __init__(self, stream_url, reconnect_delay=RECONNECT_DELAY_SEC):
        self.stream_url = stream_url
        self.reconnect_delay = reconnect_delay
        self.cap = cv2.VideoCapture(self.stream_url)
        
        self.latest_frame = None
        self.is_running = True
        self.is_connected = self.cap.isOpened()
        
        # Start the background thread to pull frames
        self.read_thread = threading.Thread(target=self._update, daemon=True)
        self.read_thread.start()

    def _update(self):
        """Background thread that constantly pulls the freshest frame."""
        while self.is_running:
            if self.is_connected:
                ret, frame = self.cap.read()
                if ret:
                    # Instantly overwrite the old frame to prevent buffer lag
                    self.latest_frame = frame
                else:
                    print("Stream dropped. Initiating reconnect...")
                    self.is_connected = False
            else:
                self._reconnect()

    def _reconnect(self):
        """Blocks the reader thread (but not the main thread) until reconnected."""
        self.cap.release()
        time.sleep(self.reconnect_delay)
        
        print(f"Attempting to reconnect to {self.stream_url}...")
        self.cap = cv2.VideoCapture(self.stream_url)
        
        if self.cap.isOpened():
            print("Reconnect successful.")
            self.is_connected = True

    def read(self):
        """Called by your main processing loop to get the absolute newest frame."""
        return self.is_connected, self.latest_frame

    def stop(self):
        self.is_running = False
        self.read_thread.join()
        self.cap.release()

cam = RobustCameraStream(CAMERA_SOURCE)

while True:
    isConnected , curr_frame = cam.read()
    if not isConnected or curr_frame is None:
        time.sleep(FRAME_READ_SLEEP_SEC)
        continue
    cv2.imshow("Camera",curr_frame)
    if cv2.waitKey(1) == ord(QUIT_KEY):
        break
cam.stop()
cv2.destroyAllWindows()
