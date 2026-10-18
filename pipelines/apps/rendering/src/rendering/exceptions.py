class RenderError(Exception):
    """
    Raised when a model cannot be rendered at all, whether it fails to load or one of its samples fails.
    The render stage catches it per model, gives up on that model and moves to the next one.
    """
