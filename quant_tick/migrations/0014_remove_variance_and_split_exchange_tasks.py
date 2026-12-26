from django.db import migrations, models


def retire_combined_task(apps, schema_editor):
    # The shared retry state cannot identify which feed failed. Leaving it in
    # place would keep reporting errors for a task that will never run again.
    states = apps.get_model("quant_tick", "TaskState").objects.using(
        schema_editor.connection.alias
    )
    states.filter(task_type="fetch_exchange_data").delete()


def retire_separate_tasks(apps, schema_editor):
    states = apps.get_model("quant_tick", "TaskState").objects.using(
        schema_editor.connection.alias
    )
    states.filter(
        task_type__in=(
            "fetch_funding",
            "fetch_exchange_candles",
            "fetch_perpetual_stats",
        )
    ).delete()


class Migration(migrations.Migration):
    dependencies = [
        ("quant_tick", "0013_trade_paths_and_candle_indexes"),
    ]

    operations = [
        migrations.RemoveField(
            model_name="candledata",
            name="realized_variance",
        ),
        migrations.AlterField(
            model_name="taskstate",
            name="task_type",
            field=models.CharField(
                choices=[
                    ("aggregate_trades", "Aggregate trades"),
                    ("aggregate_candles", "Aggregate candles"),
                    ("fetch_funding", "Fetch funding"),
                    ("fetch_exchange_candles", "Fetch exchange candles"),
                    ("fetch_perpetual_stats", "Fetch perpetual statistics"),
                    ("compact", "Compact"),
                ],
                max_length=255,
                verbose_name="task type",
            ),
        ),
        migrations.RunPython(retire_combined_task, retire_separate_tasks),
    ]
