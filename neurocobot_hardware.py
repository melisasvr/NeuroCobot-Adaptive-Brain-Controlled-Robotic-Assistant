"""
NeuroCobot Hardware Integration Module
Supports multiple EEG devices: OpenBCI, Muse, Emotiv, and simulation
"""

import numpy as np
from abc import ABC, abstractmethod
from typing import Optional, List
import time
from dataclasses import dataclass
from neurocobot_main import EEGSignal


@dataclass
class HardwareConfig:
    """Configuration for EEG hardware"""
    device_type: str  # 'openbci', 'muse', 'emotiv', 'synthetic'
    sampling_rate: int
    n_channels: int
    channel_names: List[str]
    serial_port: Optional[str] = None
    bluetooth_address: Optional[str] = None


class EEGHardwareInterface(ABC):
    """Abstract base class for EEG hardware interfaces"""
    
    def __init__(self, config: HardwareConfig):
        self.config = config
        self.is_streaming = False
    
    @abstractmethod
    def connect(self) -> bool:
        """Connect to hardware device"""
        pass
    
    @abstractmethod
    def start_stream(self):
        """Start data streaming"""
        pass
    
    @abstractmethod
    def read_sample(self) -> Optional[EEGSignal]:
        """Read one sample from the stream"""
        pass
    
    @abstractmethod
    def stop_stream(self):
        """Stop data streaming"""
        pass
    
    @abstractmethod
    def disconnect(self):
        """Disconnect from hardware"""
        pass


class OpenBCIInterface(EEGHardwareInterface):
    """
    Interface for OpenBCI Cyton (8-channel) or Ganglion (4-channel)
    Requires: pip install pyserial brainflow
    """
    
    def __init__(self, config: HardwareConfig):
        super().__init__(config)
        self.board = None
        self.board_id = None
        self.eeg_channels = []
        
    def connect(self) -> bool:
        """Connect to OpenBCI board via BrainFlow"""
        try:
            from brainflow.board_shim import BoardShim, BrainFlowInputParams, BoardIds
            
            # Determine board type
            if 'cyton' in self.config.device_type:
                self.board_id = BoardIds.CYTON_BOARD
                print("Connecting to OpenBCI Cyton (8-channel)...")
            elif 'ganglion' in self.config.device_type:
                self.board_id = BoardIds.GANGLION_BOARD
                print("Connecting to OpenBCI Ganglion (4-channel)...")
            else:
                raise ValueError("OpenBCI config must be 'openbci_cyton' or 'openbci_ganglion'")
            
            # Setup parameters
            params = BrainFlowInputParams()
            if self.config.serial_port:
                params.serial_port = self.config.serial_port
            
            # Initialize board
            BoardShim.enable_dev_board_logger()
            self.board = BoardShim(self.board_id, params)
            self.board.prepare_session()
            
            # Get EEG channel indices
            self.eeg_channels = BoardShim.get_eeg_channels(self.board_id)
            if len(self.eeg_channels) != self.config.n_channels:
                 print(f"Warning: Board reports {len(self.eeg_channels)} channels, config expects {self.config.n_channels}")

            print("OpenBCI connected successfully")
            return True
            
        except ImportError:
            print("BrainFlow not installed. Run: pip install brainflow")
            return False
        except Exception as e:
            print(f"Connection failed: {e}")
            return False
    
    def start_stream(self):
        """Start streaming data"""
        if self.board:
            self.board.start_stream()
            self.is_streaming = True
            print("OpenBCI streaming started")
    
    def read_sample(self) -> Optional[EEGSignal]:
        """
        *** FIX 1: Read all available data (non-blocking) ***
        Reads all data currently in the buffer instead of blocking for 1 second
        """
        if not self.is_streaming:
            return None
        
        try:
            # Get all data since last call
            data = self.board.get_board_data()
            
            if data.shape[1] == 0:
                # No new data
                return None
            
            # Extract EEG channels
            eeg_data = data[self.eeg_channels, :]
            
            # Keep only the channels specified in config
            if eeg_data.shape[0] > self.config.n_channels:
                eeg_data = eeg_data[:self.config.n_channels, :]
            
            return EEGSignal(
                channels=eeg_data,
                timestamp=time.time(),
                sampling_rate=self.config.sampling_rate,
                channel_names=self.config.channel_names
            )
            
        except Exception as e:
            print(f"Read error: {e}")
            return None
    
    def stop_stream(self):
        """Stop streaming"""
        if self.board and self.is_streaming:
            self.board.stop_stream()
            self.is_streaming = False
            print("OpenBCI streaming stopped")
    
    def disconnect(self):
        """Disconnect from board"""
        if self.board:
            self.board.release_session()
            print("OpenBCI disconnected")


class MuseInterface(EEGHardwareInterface):
    """
    Interface for Muse headband (2016, 2, S models)
    Requires: pip install muselsl pylsl
    """
    
    def __init__(self, config: HardwareConfig):
        super().__init__(config)
        self.inlet = None
    
    def connect(self) -> bool:
        """Connect to Muse via LSL (Lab Streaming Layer)"""
        try:
            from pylsl import StreamInlet, resolve_byprop
            
            print("Searching for Muse stream...")
            print("   (Make sure muselsl is streaming: muselsl stream)")
            
            # Find Muse stream
            streams = resolve_byprop('type', 'EEG', timeout=5)
            
            if not streams:
                print("No Muse stream found. Start with: muselsl stream")
                return False
            
            # Connect to first stream
            self.inlet = StreamInlet(streams[0])
            print("Muse connected successfully")
            return True
            
        except ImportError:
            print("pylsl not installed. Run: pip install pylsl muselsl")
            return False
        except Exception as e:
            print(f"Connection failed: {e}")
            return False
    
    def start_stream(self):
        """Muse streams automatically when connected"""
        self.is_streaming = True
        print("Muse streaming (already active)")
    
    def read_sample(self) -> Optional[EEGSignal]:
        """
        *** FIX 2: Use pull_chunk (non-blocking) ***
        Replaces the blocking for-loop with a single, non-blocking call
        """
        if not self.is_streaming or not self.inlet:
            return None
        
        try:
            # Pull a chunk of samples (max 1 second worth) with a short timeout
            samples, timestamps = self.inlet.pull_chunk(
                max_samples=self.config.sampling_rate, 
                timeout=0.1
            )
            
            if not samples:
                # No new data
                return None
            
            # Convert to numpy array (channels x samples)
            # LSL samples are (n_samples, n_channels), so we transpose
            eeg_data = np.array(samples).T
            
            # Keep only the channels specified in config
            if eeg_data.shape[0] > self.config.n_channels:
                eeg_data = eeg_data[:self.config.n_channels, :]
            
            return EEGSignal(
                channels=eeg_data,
                timestamp=time.time(),
                sampling_rate=self.config.sampling_rate,
                channel_names=self.config.channel_names
            )
            
        except Exception as e:
            print(f"Read error: {e}")
            return None
    
    def stop_stream(self):
        """Stop reading (Muse continues streaming)"""
        self.is_streaming = False
        print("Stopped reading from Muse")
    
    def disconnect(self):
        """Close connection"""
        self.inlet = None
        print("Muse disconnected")


class EmotivInterface(EEGHardwareInterface):
    """
    Interface for Emotiv EPOC/Insight
    Requires: Emotiv SDK and cortex API
    """
    
    def __init__(self, config: HardwareConfig):
        super().__init__(config)
        print("Emotiv requires the Cortex API (commercial license)")
        print("   See: https://emotiv.gitbook.io/cortex-api/")
    
    def connect(self) -> bool:
        """Connect to Emotiv via Cortex API"""
        # This requires the Emotiv Cortex SDK
        # Implementation would use websockets to communicate with Cortex service
        print("Emotiv interface not implemented (requires Cortex API)")
        return False
    
    def start_stream(self):
        pass
    
    def read_sample(self) -> Optional[EEGSignal]:
        return None
    
    def stop_stream(self):
        pass
    
    def disconnect(self):
        pass


class SyntheticEEGInterface(EEGHardwareInterface):
    """
    Synthetic EEG generator for testing
    """
    
    def __init__(self, config: HardwareConfig):
        super().__init__(config)
        self.trial_count = 0
    
    def connect(self) -> bool:
        print("Synthetic EEG generator initialized")
        return True
    
    def start_stream(self):
        self.is_streaming = True
        print("Synthetic EEG streaming started")
    
    def read_sample(self) -> Optional[EEGSignal]:
        """Generate realistic EEG patterns (1 second worth)"""
        if not self.is_streaming:
            return None
        
        # Simulate a processing delay
        time.sleep(0.5)
        
        fs = self.config.sampling_rate
        duration = 1.0
        n_samples = int(fs * duration)
        n_channels = self.config.n_channels
        
        t = np.linspace(0, duration, n_samples)
        
        # Simulate different mental states
        state = self.trial_count % 4
        
        channels = []
        for ch in range(n_channels):
            # Base oscillations
            alpha = 10 * np.sin(2 * np.pi * 10 * t)
            beta = 5 * np.sin(2 * np.pi * 20 * t)
            noise = np.random.randn(n_samples) * 3
            
            # Modulate based on state
            if state == 0:  # Left motor imagery
                if ch < 2:  # Left hemisphere
                    alpha *= 0.5
                    beta *= 0.6
                else:
                    alpha *= 1.2
            
            elif state == 1:  # Right motor imagery
                if ch >= 2 and ch < 4:  # Right hemisphere
                    alpha *= 0.5
                    beta *= 0.6
                else:
                    alpha *= 1.2
            
            elif state == 2:  # Active state
                beta *= 2.0
                alpha *= 0.7
            
            else:  # Relaxed
                alpha *= 1.8
                beta *= 0.5
            
            signal = alpha + beta + noise
            channels.append(signal)
        
        eeg_data = np.array(channels)
        self.trial_count += 1
        
        return EEGSignal(
            channels=eeg_data,
            timestamp=time.time(),
            sampling_rate=self.config.sampling_rate,
            channel_names=self.config.channel_names
        )
    
    def stop_stream(self):
        self.is_streaming = False
        print("Synthetic EEG streaming stopped")
    
    def disconnect(self):
        print("Synthetic EEG generator disconnected")


# Factory function to create appropriate interface
def create_eeg_interface(device_type: str, **kwargs) -> EEGHardwareInterface:
    """
    Factory function to create EEG interface
    
    Args:
        device_type: 'openbci_cyton', 'openbci_ganglion', 'muse', 'emotiv', or 'synthetic'
        **kwargs: Device-specific parameters
    
    Returns:
        EEGHardwareInterface instance
    """
    
    # Default configurations for each device
    configs = {
        'openbci_cyton': HardwareConfig(
            device_type='openbci_cyton',
            sampling_rate=250,
            n_channels=8,
            channel_names=['C3', 'C4', 'P3', 'P4', 'F3', 'F4', 'O1', 'O2'], # Example
            serial_port=kwargs.get('serial_port', 'COM3')  # Update for your system
        ),
        'openbci_ganglion': HardwareConfig(
            device_type='openbci_ganglion',
            sampling_rate=200,
            n_channels=4,
            channel_names=['Fp1', 'Fp2', 'C3', 'C4'],
            serial_port=kwargs.get('serial_port', 'COM3')
        ),
        'muse': HardwareConfig(
            device_type='muse',
            sampling_rate=256,
            n_channels=4,
            channel_names=['TP9', 'AF7', 'AF8', 'TP10']
        ),
        'emotiv': HardwareConfig(
            device_type='emotiv',
            sampling_rate=128,
            n_channels=14,
            channel_names=['AF3', 'F7', 'F3', 'FC5', 'T7', 'P7', 'O1', 
                          'O2', 'P8', 'T8', 'FC6', 'F4', 'F8', 'AF4']
        ),
        'synthetic': HardwareConfig(
            device_type='synthetic',
            sampling_rate=250,
            n_channels=8,
            channel_names=['C3', 'C4', 'C5', 'C6', 'F3', 'F4', 'P3', 'P4']
        )
    }
    
    # Get config
    config = configs.get(device_type, configs['synthetic'])
    
    # Create appropriate interface
    if device_type.startswith('openbci'):
        return OpenBCIInterface(config)
    elif device_type == 'muse':
        return MuseInterface(config)
    elif device_type == 'emotiv':
        return EmotivInterface(config)
    else:
        return SyntheticEEGInterface(config)


# Example usage
if __name__ == "__main__":
    print("=== NeuroCobot Hardware Interface Test ===\n")
    
    # Test different devices (uncomment the one you have)
    
    # Option 1: Synthetic (for testing)
    device = create_eeg_interface('synthetic')
    
    # Option 2: OpenBCI Cyton
    # device = create_eeg_interface('openbci_cyton', serial_port='COM3')
    
    # Option 3: Muse (requires muselsl stream to be running)
    # device = create_eeg_interface('muse')
    
    # Connect and test
    if device.connect():
        device.start_stream()
        
        print("\nCollecting 5 samples...\n")
        for i in range(5):
            print(f"Reading sample {i+1}...")
            sample = None
            # Poll for data (since it's non-blocking)
            while sample is None:
                sample = device.read_sample()
                if sample:
                    print(f"  Got Sample {i+1}:")
                    print(f"    Shape: {sample.channels.shape}")
                    print(f"    Mean amplitude: {np.mean(np.abs(sample.channels)):.2f} μV")
                    print(f"    Channel names: {sample.channel_names}\n")
                else:
                    time.sleep(0.1) # Wait briefly if no data
        
        device.stop_stream()
        device.disconnect()
    else:
        print("\nCould not connect to device")