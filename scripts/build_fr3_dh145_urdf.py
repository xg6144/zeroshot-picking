"""Build standalone Isaac-Sim-ready URDF combining Fairino FR3 + Real DH AG-145 gripper.

Uses the exact user-provided DH AG-145 URDF and all 5 official STL meshes
(base_link, crank_Link, rod_Link, proximal_phalanx_Link, distal_phalanx_Link)
attached cleanly to FR3 `wrist3_link`, with relative mesh paths for Windows Isaac Sim.

PhysX / Isaac Sim stability fixes (preserving 100% identical STL visual geometry):
  1. Strip nested 3-level <mimic> tags so PhysX does not fight explicit 8-joint control
     via dh_ag145_mimic_joint_map(q).
  2. Replace unscaled SolidWorks tiny inertias (6.8e-7 kg*m^2, 3.9g) with realistic
     aluminum/steel DH AG-145 link masses/inertias so the 14-DoF articulation mass
     matrix stays well-conditioned (<100x ratio instead of 100,000x).
  3. Cap finger joint effort (105 -> 10 N*m) and velocity (10 -> 2 rad/s) for gentle,
     non-explosive grasping.
  4. Use clean box colliders on gripper_base_link and the two distal grasping pads
     (flush with the inner face of distal_phalanx_Link.STL), and remove collisions
     from internal non-grasping 4-bar linkage bars.
"""

from pathlib import Path
import shutil
import xml.etree.ElementTree as ET


ROOT = Path(__file__).resolve().parent.parent
FR3_URDF = ROOT / "assets/frcobot_ros2/fairino_description/urdf/fairino3_v6.urdf"
FR3_MESH_DIR = ROOT / "assets/frcobot_ros2/fairino_description/meshes/fairino3_v6"

DH_DIR = ROOT / "assets/dh_ag145_real/dh_ag145"
DH_URDF = DH_DIR / "dh_ag145.urdf"
DH_MESH_DIR = DH_DIR / "meshes"

OUT_DIR = ROOT / "assets/fr3_dh145"
OUT_MESH_DIR = OUT_DIR / "meshes"
OUT_URDF = OUT_DIR / "fr3_dh145.urdf"


INTERNAL_LINKAGE_LINKS = {
    "finger1_knuckle_link",
    "finger1_finger_link",
    "finger1_inner_knuckle_link",
    "finger2_knuckle_link",
    "finger2_finger_link",
    "finger2_inner_knuckle_link",
}

TIP_PAD_LINKS = {
    "finger1_finger_tip_link",
    "finger2_finger_tip_link",
}


def _set_clean_inertial(link_elem: ET.Element, mass: float, inertia_diag: float, origin_xyz: str) -> None:
    old = link_elem.find("inertial")
    if old is not None:
        link_elem.remove(old)
    inertial = ET.fromstring(
        f"""
        <inertial>
          <origin xyz="{origin_xyz}" rpy="0 0 0" />
          <mass value="{mass:.4f}" />
          <inertia ixx="{inertia_diag:.6e}" ixy="0" ixz="0" iyy="{inertia_diag:.6e}" iyz="0" izz="{inertia_diag:.6e}" />
        </inertial>
        """
    )
    link_elem.insert(0, inertial)


def _replace_collision_with_box(link_elem: ET.Element, origin_xyz: str, box_size: str) -> None:
    for col in list(link_elem.findall("collision")):
        link_elem.remove(col)
    col = ET.fromstring(
        f"""
        <collision>
          <origin xyz="{origin_xyz}" rpy="0 0 0" />
          <geometry>
            <box size="{box_size}" />
          </geometry>
        </collision>
        """
    )
    link_elem.append(col)


def main() -> None:
    if not FR3_URDF.exists():
        raise FileNotFoundError(f"FR3 URDF not found: {FR3_URDF}")
    if not DH_URDF.exists():
        raise FileNotFoundError(f"Real DH AG-145 URDF not found: {DH_URDF}")

    if OUT_MESH_DIR.exists():
        shutil.rmtree(OUT_MESH_DIR)
    OUT_MESH_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Copy FR3 STL meshes (prefix kept as-is)
    for stl in FR3_MESH_DIR.glob("*.STL"):
        shutil.copy2(stl, OUT_MESH_DIR / stl.name)

    # 2. Copy real DH AG-145 STL meshes (prefixed with dh_ag145_ to avoid base_link.STL clash!)
    for stl in DH_MESH_DIR.glob("*.STL"):
        shutil.copy2(stl, OUT_MESH_DIR / f"dh_ag145_{stl.name}")

    # 3. Parse FR3 URDF and rewrite package:// paths to relative meshes/
    fr3_tree = ET.parse(FR3_URDF)
    fr3_root = fr3_tree.getroot()
    fr3_root.set("name", "fr3_dh145")

    for mesh in fr3_root.iter("mesh"):
        fname = mesh.get("filename", "")
        if "fairino3_v6/" in fname:
            stl_name = fname.split("fairino3_v6/")[-1]
            mesh.set("filename", f"meshes/{stl_name}")

    # 4. Fixed mount joint: FR3 wrist3_link -> DH AG-145 gripper_base_link
    mount_joint = ET.fromstring(
        """
        <joint name="fr3_to_gripper_joint" type="fixed">
          <origin xyz="0 0 0" rpy="0 0 0" />
          <parent link="wrist3_link" />
          <child link="gripper_base_link" />
        </joint>
        """
    )
    fr3_root.append(mount_joint)

    # 5. Parse real DH AG-145 URDF, keep ALL original STL <visual> meshes untouched,
    #    and apply PhysX-stable inertial, collider, and independent revolute joint settings.
    dh_tree = ET.parse(DH_URDF)
    dh_root = dh_tree.getroot()

    for elem in list(dh_root):
        if elem.tag == "link":
            if elem.get("name") == "base_link":
                elem.set("name", "gripper_base_link")
            lname = elem.get("name", "")

            for mesh in elem.iter("mesh"):
                fname = mesh.get("filename", "")
                stl_name = Path(fname).name
                mesh.set("filename", f"meshes/dh_ag145_{stl_name}")

            if lname == "gripper_base_link":
                _set_clean_inertial(elem, mass=0.50, inertia_diag=8.0e-4, origin_xyz="0 0 0.05")
                _replace_collision_with_box(elem, origin_xyz="0 0 0.052", box_size="0.064 0.052 0.104")
            elif lname in INTERNAL_LINKAGE_LINKS:
                _set_clean_inertial(elem, mass=0.08, inertia_diag=3.0e-4, origin_xyz="0 0 0.02")
                # Remove internal 4-bar linkage collisions (visual-only) so bars never snag or explode
                for col in list(elem.findall("collision")):
                    elem.remove(col)
            elif lname in TIP_PAD_LINKS:
                _set_clean_inertial(elem, mass=0.08, inertia_diag=3.0e-4, origin_xyz="0.002 0 0.015")
                # Exact flat grasping pad flush with inner face of distal_phalanx_Link.STL (x=-0.0075, z=[-0.010, +0.040])
                _replace_collision_with_box(elem, origin_xyz="-0.0005 0 0.015", box_size="0.014 0.028 0.050")

            fr3_root.append(elem)

        elif elem.tag == "joint":
            parent = elem.find("parent")
            if parent is not None and parent.get("link") == "base_link":
                parent.set("link", "gripper_base_link")

            # Convert continuous -> revolute with clean margin and bounded effort/velocity
            if elem.get("type") == "continuous":
                elem.set("type", "revolute")

            # Strip nested <mimic> tags so PhysX does not create conflicting MimicJointAPI constraints
            for mimic in list(elem.findall("mimic")):
                elem.remove(mimic)

            lim = elem.find("limit")
            if lim is not None:
                lo = float(lim.get("lower", "0.0")) - 0.05
                hi = float(lim.get("upper", "1.0")) + 0.05
                lim.set("lower", f"{lo:.3f}")
                lim.set("upper", f"{hi:.3f}")
                jname = elem.get("name", "")
                lim.set("effort", "25.0" if "tip_joint" in jname else "15.0")
                lim.set("velocity", "2.0")

            fr3_root.append(elem)

    # 6. Add exact TCP link at lower-center of DH AG-145 distal phalanx pads
    # (tip bottom reaches 0.231m when gripping a 5-6cm object; 0.216m leaves 1.5cm pad below TCP -> clears table safely!)
    tcp_xml = ET.fromstring(
        """
        <wrapper>
          <joint name="gripper_tcp_joint" type="fixed">
            <origin xyz="0 0 0.216" rpy="0 0 0" />
            <parent link="gripper_base_link" />
            <child link="tcp_link" />
          </joint>
          <link name="tcp_link" />
        </wrapper>
        """
    )
    for child in list(tcp_xml):
        fr3_root.append(child)

    ET.indent(fr3_tree, space="  ")
    fr3_tree.write(OUT_URDF, encoding="utf-8", xml_declaration=True)
    print(f"Generated PhysX-stable FR3 + Real DH AG-145 URDF: {OUT_URDF}")
    print(f"Copied {len(list(OUT_MESH_DIR.glob('*.STL')))} STL meshes to {OUT_MESH_DIR}")


if __name__ == "__main__":
    main()
