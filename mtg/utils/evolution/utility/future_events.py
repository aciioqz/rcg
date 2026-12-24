"""Future event prediction utility (not implemented yet)."""

# TODO: Accept the target entity/event, time column, historical observation window,
# and future prediction horizon explicitly; window lengths depend on the dataset.
# TODO: Build features only from information available at each prediction time and
# labels from events inside the subsequent user-specified prediction window.
# TODO: Preserve the externally separated TRAIN/TEST databases. Construct temporal
# training/validation prediction windows within TRAIN, with complete labels and
# no future-information leakage; evaluate against the fixed real TEST database.
