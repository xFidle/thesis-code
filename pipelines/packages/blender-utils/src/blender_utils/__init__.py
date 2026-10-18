import sys

# Catch 'sys.path' before loading blender, it might be useful before populating
# it with blender specific content.
SYS_PATH_WITHOUT_BLENDER = list(sys.path)
