import json

from groq import AsyncGroq

from config import SETTINGS


client = AsyncGroq(
    api_key=SETTINGS.GROQ_API_KEY
)


def create_prompt(batch):

    prompt = """
You are a sentiment classification system.

Classify each input into one of these labels:
- positive
- negative
- neutral

Return ONLY valid JSON.

Example:
{
    "101": "positive",
    "102": "negative"
}

Inputs:

"""

    for row in batch:

        prompt += f'{row["id"]}: {row["snippet"]}\n'

    return prompt


async def classify_batch(batch):

    prompt = create_prompt(batch)

    try:

        response = await client.chat.completions.create(
            model=SETTINGS.GROQ_MODEL,
            messages=[
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            temperature=SETTINGS.TEMPERATURE
        )

        content = response.choices[0].message.content

        predictions = json.loads(content)

        return predictions

    except Exception as e:

        print(f"Error during classification: {e}")

        return {}