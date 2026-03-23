import requests
import json

# -------------------------------------------------
# 1) Detect user location using IP
# -------------------------------------------------
def detect_location_ip():
    try:
        data = requests.get("http://ip-api.com/json/").json()
        if data["status"] != "success":
            return None
        return data["lat"], data["lon"], data["city"], data["country"]
    except:
        return None

# -------------------------------------------------
# 2) City → Coordinates
# -------------------------------------------------
def city_to_coords(city: str):
    url = "https://geocoding-api.open-meteo.com/v1/search"
    params = {"name": city, "count": 1}
    r = requests.get(url, params=params).json()
    
    if "results" not in r:
        return None
        
    res = r["results"][0]
    return res["latitude"], res["longitude"], res["name"], res["country"]

# -------------------------------------------------
# 3) Get Rich Weather Context for the LLM
# -------------------------------------------------
def get_rich_weather_context(lat, lon):
    url = "https://api.open-meteo.com/v1/forecast"
    
    # Grabbing both current and daily variables for a complete picture
    params = {
        "latitude": lat,
        "longitude": lon,
        "current": "temperature_2m,apparent_temperature,relative_humidity_2m,is_day,precipitation,weather_code,cloud_cover,wind_speed_10m,wind_gusts_10m",
        "daily": "temperature_2m_max,temperature_2m_min,uv_index_max,precipitation_probability_max",
        "timezone": "auto" 
    }
    
    r = requests.get(url, params=params).json()
    return r

# -------------------------------------------------
# MAIN PROGRAM
# -------------------------------------------------
if __name__ == "__main__":
    print("1) Detect my current location")
    print("2) Enter city manually")
    
    choice = input("Choose option (1/2): ")
    
    if choice == "1":
        loc = detect_location_ip()
        if not loc:
            print("Could not detect location. Try manual input.")
            exit()
        lat, lon, city, country = loc
    else:
        city_input = input("Enter city: ")
        loc = city_to_coords(city_input)
        if not loc:
            print("City not found")
            exit()
        lat, lon, city, country = loc

    weather_data = get_rich_weather_context(lat, lon)

    # Extract the nested data safely
    current = weather_data.get("current", {})
    daily = weather_data.get("daily", {})

    # -------------------------------------------------
    # Build Final JSON Payload for LLM
    # -------------------------------------------------
    llm_payload = {
        "context_type": "outfit_recommendation",
        "location": {
            "city": city,
            "country": country
        },
        "current_weather": {
            "temperature_celsius": current.get("temperature_2m"),
            "feels_like_celsius": current.get("apparent_temperature"),
            "humidity_percent": current.get("relative_humidity_2m"),
            "is_daytime": bool(current.get("is_day")),
            "precipitation_mm": current.get("precipitation"),
            "cloud_cover_percent": current.get("cloud_cover"),
            "wind_speed_kmh": current.get("wind_speed_10m"),
            "wind_gusts_kmh": current.get("wind_gusts_10m"),
            "wmo_weather_code": current.get("weather_code")
        },
        "daily_forecast": {
            # Daily arrays return lists; we grab today's value at index 0
            "high_temp_celsius": daily.get("temperature_2m_max", [None])[0],
            "low_temp_celsius": daily.get("temperature_2m_min", [None])[0],
            "max_uv_index": daily.get("uv_index_max", [None])[0],
            "max_precipitation_probability_percent": daily.get("precipitation_probability_max", [None])[0]
        }
    }

    print("\n--- JSON PAYLOAD FOR LLM ---")
    print(json.dumps(llm_payload, indent=4))