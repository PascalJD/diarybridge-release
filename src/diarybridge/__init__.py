from omegaconf import OmegaConf


def _variant_tag(name: str, policy: str, mins: object) -> str:
    return f"{name}_{policy}_t{mins}"


OmegaConf.register_new_resolver("intdiv", lambda a, b: int(a) // int(b), replace=True)
OmegaConf.register_new_resolver("variant_tag", _variant_tag, replace=True)
