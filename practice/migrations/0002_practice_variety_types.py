from django.db import migrations, models


class Migration(migrations.Migration):
    dependencies = [
        ("practice", "0001_initial"),
    ]

    operations = [
        migrations.AlterField(
            model_name="practicequestion",
            name="question_type",
            field=models.CharField(
                choices=[
                    ("find_synonym", "Find Synonym"),
                    ("find_antonym", "Find Antonym"),
                    ("ows_word", "One-Word Substitution"),
                    ("idiom_meaning", "Idiom Meaning"),
                    ("fill_blank", "Fill in the Blank"),
                    ("odd_one_out", "Odd One Out"),
                ],
                max_length=20,
            ),
        ),
    ]
