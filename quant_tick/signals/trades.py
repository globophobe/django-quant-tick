from functools import partial

from django.db import transaction
from django.db.models.signals import post_delete
from django.dispatch import receiver

from quant_tick.constants import FileData
from quant_tick.models import TradeData


@receiver(
    post_delete,
    sender=TradeData,
    dispatch_uid="trade_data_post_delete",
)
def post_delete_file_data(sender: type[TradeData], **kwargs) -> None:
    instance = kwargs["instance"]
    if getattr(instance, "_skip_signal", False):
        return
    deferred = instance.get_deferred_fields()
    for file_data in FileData:
        field_name = file_data.value
        if field_name in deferred:
            continue
        field = getattr(instance, field_name)
        if field.name:
            transaction.on_commit(
                partial(field.storage.delete, field.name),
                using=kwargs.get("using"),
                robust=True,
            )
