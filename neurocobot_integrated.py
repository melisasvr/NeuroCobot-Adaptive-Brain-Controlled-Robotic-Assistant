"""
NeuroCobot Integrated System
Combines EEG hardware, signal processing, and robot control
FIXED: Proper loop control and graceful shutdown
"""

import time
import numpy as np
from typing import Optional
import sys
import signal

# Import core system
from neurocobot_main import NeuroCobotSystem, EEGSignal

# Import hardware interfaces
from neurocobot_hardware import create_eeg_interface

# Import robot interface
from neurocobot_robot_simulator import create_robot_interface, RobotCommand as RobotCmd


class IntegratedNeuroCobotSystem:
    """
    Fully integrated system combining:
    - EEG acquisition (real or synthetic)
    - Signal processing and classification
    - Robot control (real or simulated)
    - Real-time feedback
    """
    
    def __init__(self, eeg_device='synthetic', robot_type='mock', **kwargs):
        """
        Initialize integrated system
        
        Args:
            eeg_device: 'synthetic', 'openbci_cyton', 'openbci_ganglion', 'muse'
            robot_type: 'mock' or 'pybullet'
            **kwargs: Device-specific parameters
        """
        print("=" * 70)
        print("🧠 NeuroCobot: Adaptive Brain-Controlled Robotic Assistant")
        print("=" * 70)
        
        # Initialize components
        print("\n[1/3] Initializing EEG Interface...")
        self.eeg_interface = create_eeg_interface(eeg_device, **kwargs)
        
        print("\n[2/3] Initializing Robot Interface...")
        self.robot_interface = create_robot_interface(robot_type, **kwargs)
        
        print("\n[3/3] Initializing Core System...")
        self.neurocobot = NeuroCobotSystem()
        
        # Statistics
        self.stats = {
            'samples_processed': 0,
            'commands_sent': 0,
            'commands_successful': 0,
            'commands_failed': 0,
            'start_time': None
        }
        
        self.is_running = False
        self.sample_count = 0  # Track number of samples
        self.max_samples = None  # Limit samples if needed
    
    def connect_all(self) -> bool:
        """Connect to all hardware"""
        print("\n" + "=" * 70)
        print("🔌 Connecting to Hardware...")
        print("=" * 70)
        
        # Connect EEG
        if not self.eeg_interface.connect():
            print("❌ Failed to connect to EEG device")
            return False
        
        # Connect robot
        if not self.robot_interface.connect():
            print("❌ Failed to connect to robot")
            return False
        
        print("\n✅ All systems connected and ready")
        return True
    
    def start_streaming(self):
        """Start data streams"""
        print("\n" + "=" * 70)
        print("▶️  Starting Data Streams...")
        print("=" * 70)
        
        self.eeg_interface.start_stream()
        self.stats['start_time'] = time.time()
        self.is_running = True
        
        print("\n✅ System is now live!")
        print("   Press Ctrl+C to stop\n")
        print("-" * 70)
    
    def process_loop(self, duration: Optional[int] = None, max_samples: Optional[int] = None):
        """
        Main processing loop with proper exit conditions
        
        Args:
            duration: How long to run in seconds (None = infinite)
            max_samples: Maximum number of samples to process (None = infinite)
        """
        self.max_samples = max_samples
        loop_count = 0
        no_data_count = 0
        max_no_data = 20  # Exit after 20 consecutive empty reads (1 second)
        
        try:
            while self.is_running:
                loop_count += 1
                
                # Exit condition 1: Time limit
                if duration and (time.time() - self.stats['start_time'] > duration):
                    print(f"\n✅ Reached duration limit ({duration}s)")
                    break
                
                # Exit condition 2: Sample limit
                if max_samples and self.sample_count >= max_samples:
                    print(f"\n✅ Reached sample limit ({max_samples} samples)")
                    break
                
                # Exit condition 3: No data for extended period
                if no_data_count >= max_no_data:
                    print(f"\n⚠️  No data received for {max_no_data * 0.05:.1f}s, stopping")
                    break
                
                # Read EEG sample
                eeg_signal = self.eeg_interface.read_sample()
                
                if eeg_signal is None:
                    # No data available, wait briefly
                    no_data_count += 1
                    time.sleep(0.05)
                    continue
                
                # Reset no-data counter
                no_data_count = 0
                
                # Update statistics
                self.sample_count += 1
                self.stats['samples_processed'] += 1
                
                # Process through NeuroCobot pipeline
                command = self.neurocobot.process_eeg_stream(eeg_signal)
                
                if command:
                    # Convert to robot command format
                    robot_command = RobotCmd(
                        command_type=command.command_type,
                        params=command.parameters,
                        confidence=command.confidence,
                        timestamp=command.timestamp
                    )
                    
                    # Send to robot
                    self.stats['commands_sent'] += 1
                    success = self.robot_interface.execute_command(robot_command)
                    
                    if success:
                        self.stats['commands_successful'] += 1
                        self.neurocobot.provide_feedback(command, True)
                    else:
                        self.stats['commands_failed'] += 1
                        self.neurocobot.provide_feedback(command, False)
                    
                    # Get robot state for feedback
                    robot_state = self.robot_interface.get_state()
                    print(f"   Robot State: pos={robot_state.position}, "
                          f"gripper={'CLOSED' if robot_state.is_grasping else 'OPEN'}")
                    print("-" * 70)
                
                # Brief pause to control loop rate (20 Hz max)
                time.sleep(0.05)
                
                # Progress indicator every 10 samples
                if self.sample_count % 10 == 0 and max_samples:
                    progress = (self.sample_count / max_samples) * 100
                    print(f"   [Progress: {self.sample_count}/{max_samples} samples ({progress:.0f}%)]")
        
        except KeyboardInterrupt:
            print("\n\n⚠️  Interrupted by user")
        except Exception as e:
            print(f"\n\n❌ Error in processing loop: {e}")
            import traceback
            traceback.print_exc()
        finally:
            self.is_running = False
    
    def stop_streaming(self):
        """Stop all streams"""
        print("\n" + "=" * 70)
        print("⏸️  Stopping Data Streams...")
        print("=" * 70)
        
        self.is_running = False
        self.eeg_interface.stop_stream()
        
        print("✅ Streams stopped")
    
    def disconnect_all(self):
        """Disconnect from all hardware"""
        print("\n" + "=" * 70)
        print("🔌 Disconnecting Hardware...")
        print("=" * 70)
        
        self.eeg_interface.disconnect()
        self.robot_interface.disconnect()
        
        print("✅ All hardware disconnected")
    
    def print_summary(self):
        """Print session summary"""
        print("\n" + "=" * 70)
        print("📊 Session Summary")
        print("=" * 70)
        
        if self.stats['start_time']:
            duration = time.time() - self.stats['start_time']
            print(f"   Duration: {duration:.1f} seconds")
        
        print(f"   EEG Samples Processed: {self.stats['samples_processed']}")
        print(f"   Commands Sent: {self.stats['commands_sent']}")
        print(f"   Commands Successful: {self.stats['commands_successful']}")
        print(f"   Commands Failed: {self.stats['commands_failed']}")
        
        if self.stats['commands_sent'] > 0:
            success_rate = (self.stats['commands_successful'] / 
                           self.stats['commands_sent']) * 100
            print(f"   Success Rate: {success_rate:.1f}%")
        
        # Print NeuroCobot statistics
        self.neurocobot.print_statistics()
        
        print("=" * 70)
    
    def run(self, duration: Optional[int] = None, max_samples: Optional[int] = None):
        """
        Run the complete system
        
        Args:
            duration: How long to run in seconds (None = until Ctrl+C)
            max_samples: Maximum number of samples to process (None = until Ctrl+C)
        """
        # Connect to hardware
        if not self.connect_all():
            print("\n❌ Failed to initialize system")
            return
        
        # Start streaming
        self.start_streaming()
        
        if duration:
            print(f"⏱️  Running for {duration} seconds...")
        if max_samples:
            print(f"📊 Processing up to {max_samples} samples...")
        
        # Run processing loop
        self.process_loop(duration=duration, max_samples=max_samples)
        
        # Cleanup
        self.stop_streaming()
        self.disconnect_all()
        
        # Print summary
        self.print_summary()


def main():
    """Main entry point with configuration options"""
    
    print("\n🧠 NeuroCobot Integrated System Setup\n")
    
    # Configuration options
    config = {
        'eeg_device': 'synthetic',  # Change to 'openbci_cyton', 'muse', etc.
        'robot_type': 'mock',       # Change to 'pybullet' for simulation
        'duration': 30,             # Run for 30 seconds (None = infinite)
        'max_samples': 50,          # Process 50 samples max (None = infinite)
    }
    
    # Additional device-specific parameters
    device_params = {
        # For OpenBCI:
        # 'serial_port': 'COM3',  # Windows
        # 'serial_port': '/dev/ttyUSB0',  # Linux
        # 'serial_port': '/dev/cu.usbserial-XXXX',  # Mac
        
        # For PyBullet:
        # 'gui': True,  # Show visualization
    }
    
    print("Configuration:")
    print(f"  EEG Device: {config['eeg_device']}")
    print(f"  Robot Type: {config['robot_type']}")
    print(f"  Duration: {config['duration']} seconds" if config['duration'] else "  Duration: Continuous (press Ctrl+C to stop)")
    print(f"  Max Samples: {config['max_samples']}" if config['max_samples'] else "  Max Samples: Unlimited")
    print()
    
    # Create and run system
    system = IntegratedNeuroCobotSystem(
        eeg_device=config['eeg_device'],
        robot_type=config['robot_type'],
        **device_params
    )
    
    system.run(duration=config['duration'], max_samples=config['max_samples'])
    
    print("\n✅ System shutdown complete")


# Quick test modes
def quick_test():
    """Quick 10-second test with synthetic data (20 samples)"""
    print("🧪 Running Quick Test (10 seconds or 20 samples)\n")
    
    system = IntegratedNeuroCobotSystem(
        eeg_device='synthetic',
        robot_type='mock'
    )
    system.run(duration=10, max_samples=20)


def demo_mode():
    """Demo mode - 60 seconds or 100 samples"""
    print("🎮 Running Demo Mode (60 seconds or 100 samples)\n")
    
    system = IntegratedNeuroCobotSystem(
        eeg_device='synthetic',
        robot_type='mock'
    )
    system.run(duration=60, max_samples=100)


def continuous_mode():
    """Continuous mode - runs until Ctrl+C"""
    print("♾️  Running Continuous Mode (press Ctrl+C to stop)\n")
    
    system = IntegratedNeuroCobotSystem(
        eeg_device='synthetic',
        robot_type='mock'
    )
    system.run(duration=None, max_samples=None)


if __name__ == "__main__":
    # Check command line arguments
    if len(sys.argv) > 1:
        mode = sys.argv[1].lower()
        
        if mode == 'test':
            quick_test()
        elif mode == 'demo':
            demo_mode()
        elif mode == 'continuous':
            continuous_mode()
        else:
            print(f"Unknown mode: {mode}")
            print("\nUsage:")
            print("  python neurocobot_integrated.py              # Run with default config (30s or 50 samples)")
            print("  python neurocobot_integrated.py test         # Quick test (10s or 20 samples)")
            print("  python neurocobot_integrated.py demo         # Demo mode (60s or 100 samples)")
            print("  python neurocobot_integrated.py continuous   # Continuous (until Ctrl+C)")
    else:
        # Run with default configuration
        main()