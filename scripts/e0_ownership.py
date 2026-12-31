"""Inspect the two logical parameter owners before distributed wrapping."""


def endpoint_identity(model):
    a,b=model.tok_embeddings.weight,model.lm_head.weight
    if a is b:
        return "SHARED_PARAMETER"
    if a.device.type=="meta" or b.device.type=="meta":
        return "REVIEW"
    if a.device==b.device and a.untyped_storage().data_ptr()==b.untyped_storage().data_ptr():
        return "REVIEW"
    return "DISTINCT_PARAMETERS"
