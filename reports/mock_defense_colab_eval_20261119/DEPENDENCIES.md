# Colab runner dependencies. Keep Colab's preinstalled CUDA PyTorch wheel.
# It must be PyTorch >= 2.6 because FILLY uses restricted `weights_only`
# loading and strict assign=True checkpoint loading.
# Mixed precision is optional and explicit: `--precision auto` chooses BF16
# only if the active GPU reports support; otherwise it uses float32.
