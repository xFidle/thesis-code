DEBUG ?= 0

ifeq ($(DEBUG),1)
REDIRECT =
else
REDIRECT = >/dev/null
endif

# TODO: change to natvie blender
preprocess:
	flatpak run org.blender.Blender --background --python scripts/preprocess.py $(REDIRECT)
