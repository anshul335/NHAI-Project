import time
from config import (
    ALARM_THRESHOLD_SEC, SIMULATION_FPS, SIMULATION_STEP_SEC,
    FIRE_START_TIME_SEC, FIRE_BOX, FIRE_FLICKER_PERIOD, FIRE_FLICKER_SCALE,
    LED_FLASH_FREQ_HZ, LED_BOX, STATUS_PRINT_INTERVAL,
)

class StubFireDetector:
    """A dummy model that outputs fake bounding boxes based on the scenario."""
    def __init__(self, scenario):
        self.scenario = scenario

    def predict(self, elapsed_time):
        """Simulates AI inference by returning bounding boxes based on the timeline."""
        boxes = []
        
        if self.scenario == "REAL_FIRE":
            # Fire starts at FIRE_START_TIME_SEC and burns continuously.
            # It naturally wiggles/flickers, changing size slightly.
            if elapsed_time >= FIRE_START_TIME_SEC:
                boxes.append({
                    "id": "fire",
                    "x": FIRE_BOX["x"], "y": FIRE_BOX["y"],
                    "w": FIRE_BOX["w"],
                    "h": FIRE_BOX["h"] + (elapsed_time % FIRE_FLICKER_PERIOD) * FIRE_FLICKER_SCALE,
                })
                
        elif self.scenario == "FLICKERING_LED":
            # An emergency vehicle's LED strobe light
            if int(elapsed_time * LED_FLASH_FREQ_HZ) % 2 == 0:
                boxes.append({
                    "id": "light",
                    "x": LED_BOX["x"], "y": LED_BOX["y"],
                    "w": LED_BOX["w"], "h": LED_BOX["h"],
                })
                
        return boxes

def run_simulation(scenario_name):
    print(f"\n--- RUNNING SCENARIO: {scenario_name} ---")
    detector = StubFireDetector(scenario_name)
    
    consecutive_fire_time = 0.0
    last_detection_time = None
    
    total_steps = int(SIMULATION_FPS / SIMULATION_STEP_SEC)  # 100 steps for 10s at 10 FPS
    
    for step in range(total_steps):
        current_time = step * SIMULATION_STEP_SEC
        
        # 1. Run the stub inference
        detections = detector.predict(current_time)
        
        # 2. Temporal Validation Logic (The "Watchdog")
        if len(detections) > 0:
            if last_detection_time is None:
                # First time seeing a detection
                last_detection_time = current_time
            else:
                # Accumulate the time this detection has existed
                time_delta = current_time - last_detection_time
                consecutive_fire_time += time_delta
                last_detection_time = current_time
        else:
            # The detection disappeared! Reset the timer.
            consecutive_fire_time = 0.0
            last_detection_time = None

        # 3. Trigger Alarm if threshold met
        if consecutive_fire_time >= ALARM_THRESHOLD_SEC:
            print(f"[{current_time:.1f}s] 🚨 ALARM TRIGGERED! Threat persisted for {ALARM_THRESHOLD_SEC} seconds. 🚨")
            break # Stop the simulation once alarm fires
            
        # Optional: Print status to see what is happening
        if step % STATUS_PRINT_INTERVAL == 0:  # Print once per simulated second
            status = "Detected" if detections else "Clear"
            print(f"[{current_time:.1f}s] Status: {status} | Threat timer: {consecutive_fire_time:.1f}s")

# Run both scripts
run_simulation("REAL_FIRE")
run_simulation("FLICKERING_LED")



# Not written by me 