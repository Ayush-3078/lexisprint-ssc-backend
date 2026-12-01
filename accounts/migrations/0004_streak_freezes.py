from django.db import migrations, models


class Migration(migrations.Migration):
    dependencies = [
        ("accounts", "0003_backfill_display_name"),
    ]

    operations = [
        migrations.AddField(
            model_name="user",
            name="streak_freeze_used_on",
            field=models.DateField(blank=True, null=True),
        ),
        migrations.AddField(
            model_name="user",
            name="streak_freezes",
            field=models.PositiveSmallIntegerField(default=0),
        ),
    ]
