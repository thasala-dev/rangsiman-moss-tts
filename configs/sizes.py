"""Candidate student sizes (Phase 4: try several, pick on size+RTF+RAM+MOS+CER)."""
SIZES = {
    "xs": dict(hidden_channels=128, inter_channels=128, filter_channels=512, n_layers=4, up_init_c=256, dp_filter=192),
    "s":  dict(hidden_channels=192, inter_channels=192, filter_channels=768, n_layers=6, up_init_c=384),
    "m":  dict(),
    "l":  dict(hidden_channels=256, inter_channels=256, filter_channels=1024, n_layers=6, up_init_c=512, dp_filter=384),
}
