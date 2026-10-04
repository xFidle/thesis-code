import os

# The whole application runs using blenderproc framework.
# To be able to run it in external bpy module, rather than within
# integrated blender environment, this flag must be set.
os.environ["USE_EXTERNAL_BPY_MODULE"] = "1"
