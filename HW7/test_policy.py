import pybullet as p
import pybullet_data
import numpy as np
import os
import time
import torch
import pickle
from models import MLPPolicy
from robot import Panda
from train_policy import train_model

# parameters
control_dt = 1. / 240.

# create simulation and place camera
physicsClient = p.connect(p.GUI)
p.setGravity(0, 0, -9.81)
p.configureDebugVisualizer(p.COV_ENABLE_GUI, 0)
p.resetDebugVisualizerCamera(cameraDistance=1.0, 
                                cameraYaw=40.0,
                                cameraPitch=-30.0, 
                                cameraTargetPosition=[0.5, 0.0, 0.2])

# load the objects
urdfRootPath = pybullet_data.getDataPath()
plane = p.loadURDF(os.path.join(urdfRootPath, "plane.urdf"), basePosition=[0, 0, -0.625])
table = p.loadURDF(os.path.join(urdfRootPath, "table/table.urdf"), basePosition=[0.5, 0, -0.625])
cube = p.loadURDF(os.path.join(urdfRootPath, "cube_small.urdf"), basePosition=[0.5, 0, 0.025])

# load the robot
jointStartPositions = [0.0, 0.0, 0.0, -2*np.pi/4, 0.0, np.pi/2, np.pi/4, 0.0, 0.0, 0.04, 0.04]
panda = Panda(basePosition=[0, 0, 0],
                baseOrientation=p.getQuaternionFromEuler([0, 0, 0]),
                jointStartPositions=jointStartPositions)

# load the trained model
model = MLPPolicy(state_dim=6, hidden_dim=64, action_dim=3)
model.load_state_dict(torch.load('model_weights'))
model.eval()

# dagger setup - load existing dataset and set error threshold
dataset = pickle.load(open("dataset.pkl", "rb"))
threshold = 0.2

# test and see how your learned policy does!
n_tests = 10
action_magnitude = 0.1
for test_idx in range(n_tests):

    # reset the robot
    panda.reset(jointStartPositions)
    cube_position = np.random.uniform([0.6, -0.3, 0.025], [0.9, +0.3, 0.025])
    p.resetBasePositionAndOrientation(cube, cube_position, p.getQuaternionFromEuler([0, 0, 0]))

    # run sequence of position and gripper commands
    for time_idx in range(1000):

        # get the robot's position
        robot_state = panda.get_state()
        robot_pos = np.array(robot_state["ee-position"])

        # get the state
        state = torch.FloatTensor(robot_pos.tolist() + cube_position.tolist())

        # dagger action selection - error based intervention
        error = np.linalg.norm(cube_position - robot_pos)

        if error < threshold:
            # robot is close enough - use learned policy
            action = model(torch.FloatTensor(state)).detach().numpy()
            if np.linalg.norm(action) > action_magnitude:
                action *= action_magnitude / np.linalg.norm(action)
        else:
            # robot is too far off - expert takes over
            action = cube_position - robot_pos
            if np.linalg.norm(action) > action_magnitude:
                action *= action_magnitude / np.linalg.norm(action)
            # save expert correction to dataset
            dataset.append(state.tolist() + action.tolist())

        # move the robot with action
        panda.move_to_pose(robot_pos + action, ee_rotz=0, positionGain=0.01)
        p.stepSimulation()
        time.sleep(control_dt)

# dagger block 3 - save dataset and retrain once after all episodes
pickle.dump(dataset, open("dataset.pkl", "wb"))
print("total dataset size:", len(dataset))
model = train_model("dataset.pkl")
model.eval()
print("model retrained and reloaded")
