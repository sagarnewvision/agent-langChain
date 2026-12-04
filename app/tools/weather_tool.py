from typing import Literal

import requests
from langchain.tools import tool

GEO_URL = "https://geocoding-api.open-meteo.com/v1/search"
WEATHER_URL = "https://api.open-meteo.com/v1/forecast"


@tool
def weather_search(
    city: str,
    temperature_unit: Literal["celsius", "fahrenheit"] = "celsius",
) -> str:
    """Get current weather for a city, choosing Celsius or Fahrenheit."""
    try:
        geo_response = requests.get(
            GEO_URL, params={"name": city, "count": 1, "language": "en"},
            timeout=15,
        )
        geo_response.raise_for_status()
        locations = geo_response.json().get("results", [])
        if not locations:
            return f"Could not find location: {city}"

        location = locations[0]
        weather_response = requests.get(
            WEATHER_URL,
            params={
                "latitude": location["latitude"],
                "longitude": location["longitude"],
                "temperature_unit": temperature_unit,
                "current": (
                    "temperature_2m,relative_humidity_2m,"
                    "apparent_temperature,weather_code"
                ),
            },
            timeout=15,
        )
        weather_response.raise_for_status()
        current = weather_response.json().get("current", {})
        unit_label = "°F" if temperature_unit == "fahrenheit" else "°C"
        return (
            f"Location: {location.get('name')}, "
            f"{location.get('country', '')}\n"
            f"Temperature: {current.get('temperature_2m')} {unit_label}\n"
            f"Feels like: {current.get('apparent_temperature')} {unit_label}\n"
            f"Humidity: {current.get('relative_humidity_2m')}%\n"
            f"Weather code: {current.get('weather_code')}"
        )
    except requests.RequestException as exc:
        return f"Weather API request failed: {exc}"
