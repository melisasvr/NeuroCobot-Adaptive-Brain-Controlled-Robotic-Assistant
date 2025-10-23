"""
NeuroCobot Robot Simulator Integration
Uses a mock robot interface to simulate xarm/xarm6_with_gripper.urdf and random_urdfs/704/704.urdf
No external simulator dependencies
"""

import numpy as np
from abc import ABC, abstractmethod
from typing import Optional, Dict
import time
from dataclasses import dataclass
from enum import Enum


class CommandType(Enum):
    """Enum for robot command types"""
    MOVE_FORWARD = "move_forward"
    MOVE_BACKWARD = "move_backward"
    MOVE_LEFT = "move_left"
    MOVE_RIGHT = "move_right"
    GRASP = "grasp"
    RELEASE = "release"
    STOP = "stop"
    IDLE = "idle"  # Added to match neurocobot_main.py


@dataclass
class RobotCommand:
    """Robot command structure"""
    command_type: CommandType
    params: Dict
    confidence: float
    timestamp: float


@dataclass
class RobotState:
    """Current state of the robot"""
    position: np.ndarray  # [x, y, z]
    orientation: np.ndarray  # [roll, pitch, yaw]
    gripper_state: float  # 0 (open) to 1 (closed)
    velocity: np.ndarray  # [vx, vy, vz]
    is_grasping: bool
    timestamp: float


class RobotInterface(ABC):
    """Abstract base class for robot control"""
    
    def __init__(self):
        self.state = None
        self.is_connected = False
    
    @abstractmethod
    def connect(self) -> bool:
        """Connect to robot"""
        pass
    
    @abstractmethod
    def get_state(self) -> RobotState:
        """Get current robot state"""
        pass
    
    @abstractmethod
    def execute_command(self, command: RobotCommand) -> bool:
        """Execute a robot command"""
        pass
    
    @abstractmethod
    def emergency_stop(self):
        """Immediately halt all motion"""
        pass
    
    @abstractmethod
    def disconnect(self):
        """Disconnect from robot"""
        pass


class MockRobotInterface(RobotInterface):
    """
    Mock robot for testing without simulation
    Simulates a robot using xarm/xarm6_with_gripper.urdf and random_urdfs/704/704.urdf
    """
    
    def __init__(self):
        super().__init__()
        self.position = np.array([0.5, 0.0, 0.5])  # Starting position
        self.gripper_open = True
        self.robot_urdf = "xarm/xarm6_with_gripper.urdf"  # Reference for context
        self.target_urdf = "random_urdfs/704/704.urdf"   # Reference for context
    
    def connect(self) -> bool:
        self.is_connected = True
        print(f"Mock robot connected (simulating {self.robot_urdf})")
        print(f"Target object: {self.target_urdf}")
        return True
    
    def get_state(self) -> RobotState:
        return RobotState(
            position=self.position,
            orientation=np.array([0.0, 0.0, 0.0]),
            gripper_state=0.0 if self.gripper_open else 1.0,
            velocity=np.array([0.0, 0.0, 0.0]),
            is_grasping=not self.gripper_open,
            timestamp=time.time()
        )
    
    def execute_command(self, command: RobotCommand) -> bool:
        """Simulate command execution by updating state"""
        try:
            command_value = command.command_type.value  # Use .value for compatibility
            
            if command_value == "move_left":
                self.position[1] += 0.1
                print("  → Moving LEFT")
                
            elif command_value == "move_right":
                self.position[1] -= 0.1
                print("  → Moving RIGHT")
                
            elif command_value == "move_forward":
                self.position[0] += 0.1
                print("  → Moving FORWARD")
                
            elif command_value == "move_backward":
                self.position[0] -= 0.1
                print("  → Moving BACKWARD")
                
            elif command_value == "grasp":
                self.gripper_open = False
                print(f"  → GRASPING object at {self.target_urdf}")
                
            elif command_value == "release":
                self.gripper_open = True
                print("  → RELEASING object")
                
            elif command_value == "stop":
                print("  → STOPPING")
            
            elif command_value == "idle":
                print("  → IDLE")
            
            print(f"      Mock Position: ({self.position[0]:.2f}, {self.position[1]:.2f}, {self.position[2]:.2f})")
            return True
            
        except Exception as e:
            print(f"Command execution error: {e}")
            return False
    
    def emergency_stop(self):
        print("  🛑 EMERGENCY STOP")
    
    def disconnect(self):
        self.is_connected = False
        print("Mock robot disconnected")


# Factory function
def create_robot_interface(robot_type: str = 'mock', **kwargs) -> RobotInterface:
    """
    Create robot interface
    
    Args:
        robot_type: 'mock' (only option currently)
        **kwargs: Robot-specific parameters
    
    Returns:
        RobotInterface instance
    """
    if robot_type == 'mock':
        return MockRobotInterface()
    else:
        print(f"Unknown robot type '{robot_type}', using mock")
        return MockRobotInterface()


# Test the robot simulator
if __name__ == "__main__":
    print("=== NeuroCobot Robot Simulator Test ===\n")
    
    # Use mock robot for testing
    robot_type = 'mock'
    robot = create_robot_interface(robot_type)
    
    if robot.connect():
        print("\nTesting robot commands...\n")
        
        # Simulate some commands
        test_commands = [
            RobotCommand(CommandType.MOVE_FORWARD, {}, 0.8, time.time()),
            RobotCommand(CommandType.MOVE_LEFT, {}, 0.75, time.time()),
            RobotCommand(CommandType.GRASP, {}, 0.85, time.time()),
            RobotCommand(CommandType.MOVE_RIGHT, {}, 0.78, time.time()),
            RobotCommand(CommandType.RELEASE, {}, 0.82, time.time()),
        ]
        
        for i, cmd in enumerate(test_commands):
            print(f"Command {i+1}: {cmd.command_type.value} (conf: {cmd.confidence:.2f})")
            robot.execute_command(cmd)
            time.sleep(0.5)  # Short delay to observe action
            
        robot.disconnect()