import argparse

import numpy as np

parser = argparse.ArgumentParser()
parser.add_argument(
    "scene",
    nargs="?",
    default="examples/resources/scene.obj",
    help="Path to the scene.obj file",
)
parser.add_argument(
    "output_dir",
    nargs="?",
    default="examples/basics/camera_sampling/output",
    help="Path to where the final files, will be saved",
)
args = parser.parse_args()


import blenderproc as bproc
bproc.init()

# load the objects into the scene
objs = bproc.loader.load_blend(args.scene)

# define a light and set its location and energy level
light = bproc.types.Light()
light.set_type("POINT")
light.set_location([0, 0, 10])
light.set_energy(1000)

# Find point of interest, all cam poses should look towards it
meshes = [o for o in objs if isinstance(o, bproc.types.MeshObject)]
poi = bproc.object.compute_poi(meshes)
# Sample five camera poses
for i in range(5):
    # Sample random camera location above objects
    location = np.random.uniform([-15, -15, 5], [15, 15, 10])
    # Compute rotation based on vector going from location towards poi
    rotation_matrix = bproc.camera.rotation_from_forward_vec(
        poi - location, inplane_rot=np.random.uniform(-0.7854, 0.7854)
    )
    # Add homog cam pose based on location an rotation
    cam2world_matrix = bproc.math.build_transformation_mat(location, rotation_matrix)
    bproc.camera.add_camera_pose(cam2world_matrix)

# activate normal and depth rendering
bproc.renderer.enable_normals_output()
bproc.renderer.enable_depth_output(activate_antialiasing=False)

# render the whole pipeline
data = bproc.renderer.render()

# write the data to a .hdf5 container
bproc.writer.write_hdf5(args.output_dir, data)
