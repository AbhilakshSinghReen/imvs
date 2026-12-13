from safetensors.torch import load_file


def load_checkpoint(model, weights_path, device):
    state_dict = load_file(weights_path, device="cpu")
    model.load_state_dict(state_dict, strict=True)
    model = model.to(device)
    return model
