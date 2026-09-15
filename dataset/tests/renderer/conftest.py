# Importing `bpy` replaces the standalone `mathutils` wheel in `sys.modules` with Blender's
# own built-in module, so a `mathutils` imported before it yields a *different* `Vector`
# class than the one `renderer.standardization.models` ends up using -- and the two compare
# unequal even when they hold identical numbers. Pulling the renderer package in here, from
# the topmost conftest, forces the swap to happen before any test module touches mathutils.
import renderer.standardization  # noqa: F401
