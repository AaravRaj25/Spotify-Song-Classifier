import spotipy
from spotipy.oauth2 import SpotifyClientCredentials

# Authenticate (You need a Client ID from Spotify for Developers)
sp = spotipy.Spotify(auth_manager=SpotifyClientCredentials(client_id="YOUR_ID",
                                                           client_secret="YOUR_SECRET"))

# Get audio features for a track
track_id = '4uLU6hMCjMI75M1A2tKUQC' # Example: "Never Gonna Give You Up"
features = sp.audio_features(track_id)[0]
print(features['danceability'], features['energy'])