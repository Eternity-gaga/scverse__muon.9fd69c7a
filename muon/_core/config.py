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
        """TODO: Implement this function"""
        # Store current options for restoration later
        self.mudata_opts = mudata_config.OPTIONS.copy()
        self.opts = OPTIONS.copy()
    
        # Validate options (though _VALID_OPTIONS is empty in given code)
        for k in kwargs:
            if k not in _VALID_OPTIONS and _VALID_OPTIONS:
                raise ValueError(f"{k} is not a valid option")
    
        # Apply new options
        self._apply(kwargs)

    def _apply(self, opts):
        OPTIONS.update(opts)

    def __enter__(self):
        log.info("Using custom muon options in the new context...")
        return {**mudata_config.OPTIONS, **OPTIONS}

    def __exit__(self, exc_type, exc_val, exc_tb):
        log.info(f"Returning to the previously defined mudata options: {self.mudata_opts}")
        log.info(f"Returning to the previously defined muon options: {self.opts}")
        mudata_config.set_options(**self.mudata_opts)
        self._apply(self.opts)
