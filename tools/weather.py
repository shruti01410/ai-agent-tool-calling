"""
Live weather lookup tool using Open-Meteo API.
100% free, requires no API key, and provides geocoding + current meteorological conditions.
"""

from typing import Any, Dict
import requests

GEOCODING_URL = "https://geocoding-api.open-meteo.com/v1/search"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
REQUEST_TIMEOUT = 10  # Seconds

# WMO Weather interpretation codes (WW) mapping
WMO_WEATHER_CODES = {
    0: "Clear sky",
    1: "Mainly clear",
    2: "Partly cloudy",
    3: "Overcast",
    45: "Foggy",
    48: "Depositing rime fog",
    51: "Light drizzle",
    53: "Moderate drizzle",
    55: "Dense drizzle",
    56: "Light freezing drizzle",
    57: "Dense freezing drizzle",
    61: "Slight rain",
    63: "Moderate rain",
    65: "Heavy rain",
    66: "Light freezing rain",
    67: "Heavy freezing rain",
    71: "Slight snow fall",
    73: "Moderate snow fall",
    75: "Heavy snow fall",
    77: "Snow grains",
    80: "Slight rain showers",
    81: "Moderate rain showers",
    82: "Violent rain showers",
    85: "Slight snow showers",
    86: "Heavy snow showers",
    95: "Thunderstorm",
    96: "Thunderstorm with slight hail",
    99: "Thunderstorm with heavy hail",
}


def get_weather(city: str) -> Dict[str, Any]:
    """
    Fetches the current live weather for a given city name via Open-Meteo.

    Args:
        city: The name of the city, e.g., 'Bengaluru', 'Delhi', 'New York'.

    Returns:
        Dict with status, city, country, temperature, humidity, wind, and conditions or error.
    """
    if not city or not city.strip():
        return {
            "status": "error",
            "city": city,
            "error": "City name cannot be empty.",
        }

    clean_city = city.strip()

    # Step 1: Geocode city name to latitude and longitude
    try:
        geo_params = {
            "name": clean_city,
            "count": 1,
            "language": "en",
            "format": "json",
        }
        geo_headers = {"User-Agent": "Task2AgentBot/1.0 (educational-weather-tool)"}
        geo_resp = requests.get(
            GEOCODING_URL,
            params=geo_params,
            headers=geo_headers,
            timeout=REQUEST_TIMEOUT,
        )
        geo_resp.raise_for_status()
        geo_data = geo_resp.json()

        results = geo_data.get("results")
        if not results or len(results) == 0:
            return {
                "status": "error",
                "city": clean_city,
                "error": f"City '{clean_city}' could not be found. Please check spelling.",
            }

        location = results[0]
        latitude = location.get("latitude")
        longitude = location.get("longitude")
        resolved_name = location.get("name", clean_city)
        country = location.get("country", "")
        admin_region = location.get("admin1", "")

    except requests.Timeout:
        return {
            "status": "error",
            "city": clean_city,
            "error": "Weather geocoding request timed out. Please try again.",
        }
    except requests.RequestException as e:
        return {
            "status": "error",
            "city": clean_city,
            "error": f"Network error during geocoding: {str(e)}",
        }
    except Exception as e:
        return {
            "status": "error",
            "city": clean_city,
            "error": f"Unexpected error while resolving city: {str(e)}",
        }

    # Step 2: Fetch current weather for latitude and longitude
    try:
        weather_params = {
            "latitude": latitude,
            "longitude": longitude,
            "current": [
                "temperature_2m",
                "relative_humidity_2m",
                "apparent_temperature",
                "precipitation",
                "weather_code",
                "wind_speed_10m",
            ],
            "temperature_unit": "celsius",
            "wind_speed_unit": "kmh",
            "timezone": "auto",
        }
        weather_resp = requests.get(
            FORECAST_URL,
            params=weather_params,
            headers=geo_headers,
            timeout=REQUEST_TIMEOUT,
        )
        weather_resp.raise_for_status()
        weather_data = weather_resp.json()

        current = weather_data.get("current", {})
        weather_code = current.get("weather_code", 0)
        condition_desc = WMO_WEATHER_CODES.get(weather_code, "Unknown conditions")

        temp_c = current.get("temperature_2m")
        feels_like_c = current.get("apparent_temperature")
        humidity = current.get("relative_humidity_2m")
        wind_speed = current.get("wind_speed_10m")
        precipitation = current.get("precipitation", 0.0)

        return {
            "status": "success",
            "city": resolved_name,
            "region": admin_region,
            "country": country,
            "coordinates": {"latitude": latitude, "longitude": longitude},
            "temperature_c": temp_c,
            "feels_like_c": feels_like_c,
            "relative_humidity_percent": humidity,
            "wind_speed_kmh": wind_speed,
            "precipitation_mm": precipitation,
            "condition": condition_desc,
        }

    except requests.Timeout:
        return {
            "status": "error",
            "city": clean_city,
            "error": "Weather forecast service timed out.",
        }
    except requests.RequestException as e:
        return {
            "status": "error",
            "city": clean_city,
            "error": f"Network error during weather retrieval: {str(e)}",
        }
    except Exception as e:
        return {
            "status": "error",
            "city": clean_city,
            "error": f"Unexpected error while fetching forecast: {str(e)}",
        }
