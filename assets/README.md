# Robot Assets Setup

Third-party robot CAD/STL meshes are not redistributed in this public repository.
To build the combined `assets/fr3_dh145/fr3_dh145.urdf` locally:

1. Clone the official Fairino FR3 description into `assets/frcobot_ros2`:
   ```bash
   git clone https://github.com/FAIR-INNOVATION/frcobot_ros2.git assets/frcobot_ros2
   ```
2. Place your DH-Robotics AG-145 URDF and STL meshes under `assets/dh_ag145_real/dh_ag145/` (`dh_ag145.urdf` + `meshes/*.STL`).
3. Generate the standalone PhysX-ready URDF:
   ```bash
   python scripts/build_fr3_dh145_urdf.py
   ```
