New Task Environments — ManiSkill3
Your First Step
Before writing any code, explore the repository and read the following files:

envs/__init__.py

envs/base_construction.py

envs/construction_primitive.py

envs/construction_objaverse.py

construction_sim/assets/ — list the folder structure to understand what assets are available

Also check the installed ManiSkill3 package to understand what robots are available:

Look inside mani_skill/agents/robots/__init__.py to find the exact class names and
robot_uids strings for the Fetch mobile manipulator and the Panda Stick Tool.

Once you have read all of the above, stop and summarise to me:

The pattern used in existing envs (class structure, how scenes are loaded, how success is evaluated)

What assets are available (meshes, textures, collision files)

The exact robot UIDs and class names for Fetch and Panda Stick Tool

Do not write any code until I confirm your summary is correct.

What We Are Building
Two new task environments to be added to the envs/ folder, registered in envs/__init__.py,
following the exact same code style and patterns as the existing environments.

Task 1 — Material Handling
Goal: A Fetch mobile manipulator picks up a brick from a source location, navigates to a
goal location, and places it down there.

Fixed requirements:

Robot: Fetch mobile manipulator

Object: brick (use existing brick assets from the repo)

The scene must have a clearly marked goal zone the robot must deliver the brick to

Success: brick is at the goal zone and the gripper is open, held for several steps

Must include a dense reward function with multiple stages

Before implementing, ask me about:

How far apart the source and goal zones should be

How you plan to structure the scene (what the goal zone looks like visually)

Your reward function design — what stages and weights you are considering

Any assumptions you are making about the Fetch robot's gripper joints

Task 2 — Demolition
Goal: A Panda + Stick Tool robot swings its stick into a wall of stacked bricks
and causes it to collapse.

Fixed requirements:

Robot: Panda with Stick Tool

Scene: a wall of stacked brick actors — each brick is a separate dynamic rigid body,
no joints between them, they rest on each other through contact physics only

Success mechanic: force threshold — when the contact force between the stick and any brick
exceeds a set threshold, the hit is confirmed. A second condition checks that enough bricks
have been displaced from their original positions (wall has collapsed).

Must include a dense reward function with multiple stages

Before implementing, ask me about:

How many bricks in the wall and how they are arranged

The force threshold value to use

How many bricks need to be displaced to count as a successful collapse

Your plan for detecting contact forces in SAPIEN (show me the approach before coding it)

General Rules
Follow the exact same code style, import structure, and patterns as the existing envs

Use only assets already present in the repo — do not download or generate new ones

Register both new envs in envs/__init__.py

After finishing each file, run a quick import check and show me the result:

bash
python -c "from envs.material_handling import MaterialHandlingEnv; print('OK')"
python -c "from envs.demolition import DemolitionEnv; print('OK')"
If anything is unclear or you have a design choice to make, ask me before proceeding