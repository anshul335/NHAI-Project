# ============================================================
# NHAI Project — Central Configuration
# All tuneable "magic numbers" live here.
# ============================================================

# ---- Camera / Stream Settings ----
CAMERA_SOURCE           = 0       # 0 = default webcam, or an RTSP URL string
RECONNECT_DELAY_SEC     = 3       # seconds to wait before reconnecting a dropped stream
FRAME_READ_SLEEP_SEC    = 0.1     # sleep when no frame is available yet

# ---- YOLO Model Settings ----
MODEL_WEIGHTS           = "best.pt"
CONFIDENCE_THRESHOLD    = 0.4     # minimum confidence to keep a detection
THREAT_LABELS           = ["fire", "smoke"]   # class names that count as threats

# ---- Display / UI ----
DISPLAY_WINDOW_NAME     = "Fire and smoke detector"
TEXT_POSITION           = (20, 50)   # (x, y) for the on-screen warning text
QUIT_KEY                = "q"

# ---- Fake-Fire Simulation ----
ALARM_THRESHOLD_SEC     = 3.0     # seconds of continuous detection before alarm
SIMULATION_DURATION_SEC = 10.0    # total simulated time
SIMULATION_FPS          = 10      # frames per simulated second
SIMULATION_STEP_SEC     = 0.1     # 1 / SIMULATION_FPS

# Stub fire scenario parameters
FIRE_START_TIME_SEC     = 2.0     # when the simulated fire first appears
FIRE_BOX               = {"x": 100, "y": 100, "w": 50, "h": 50}
FIRE_FLICKER_PERIOD     = 0.5     # modulo period for height wiggle
FIRE_FLICKER_SCALE      = 10      # multiplier for the wiggle

LED_FLASH_FREQ_HZ       = 2       # multiplier in `int(t * freq) % 2`
LED_BOX                 = {"x": 300, "y": 200, "w": 20, "h": 20}

STATUS_PRINT_INTERVAL   = 10      # print status every N steps (= once per simulated second)
