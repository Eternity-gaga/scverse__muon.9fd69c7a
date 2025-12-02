from mudata._core import config as mudata_config
import logging as log

OPTIONS = {}

_VALID_OPTIONS = {}


class set_options:
    """
    Control muon options.

    MuData options are passed to MuData's set_options.

    Available options:

    - ``display_style``: MuData object representation to use
      in notebooks. Use ``'text'`` (default) for the plain text
      representation, and ``'html'`` for the HTML representation.

    Options can be set in the context:

    >>> with mu.set_options(display_style='html'):
    ...     print("Options are applied here")

    ... or globally:

    >>> mu.set_options(display_style='html')
    """

    def __init__(self, **kwargs):
        """Initialize the options context manager with new option values."""
        self._old_opts = {}
        self._new_opts = kwargs
        # Validate options
        for key in self._new_opts:
            if key not in _VALID_OPTIONS:
                log.warning(f"Ignoring unknown option: {key}")
                del self._new_opts[key]

    def _apply(self, opts):
        """Apply the given options to both global OPTIONS and mudata config."""
        for key, value in opts.items():
            OPTIONS[key] = value
            try:
                mudata_config.set_options(**{key: value})
            except Exception as e:
                log.warning(f"Failed to set option {key} in mudata config: {str(e)}")

    def __enter__(self):
        """Enter the context, saving current options and applying new ones."""
        # Save current values of options we're about to change
        for key in self._new_opts:
            self._old_opts[key] = OPTIONS.get(key)
        # Apply new options
        self._apply(self._new_opts)
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Exit the context, restoring previous options."""
        # Restore old options
        self._apply(self._old_opts)
