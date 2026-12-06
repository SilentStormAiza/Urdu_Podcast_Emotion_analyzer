import pandas as pd
import numpy as np

REQUIRED = ["start_s", "transcript"]

def validate_columns(df):
    """Checks if the uploaded CSV has the required columns."""
    missing = [col for col in REQUIRED if col not in df.columns]
    return missing

def clean_input(df):
    """Cleans the input dataframe, ensuring numeric start_s and dropping broken rows."""
    df = df.copy()
    
    # Ensure start_s is numeric
    df["start_s"] = pd.to_numeric(df["start_s"], errors="coerce")
    n_dropped = df["start_s"].isna().sum()
    
    # Drop rows where start_s is missing
    df = df.dropna(subset=["start_s"]).reset_index(drop=True)
    
    # Calculate minutes for the timeline
    df["t_min"] = df["start_s"] / 60.0
    df["bin5"] = (df["t_min"] // 5).astype(int)
    
    # Ensure transcript is string and fill NAs
    if "transcript" in df.columns:
        df["transcript"] = df["transcript"].fillna("").astype(str)
        
    return df, n_dropped

def is_unreadable(text):
    """Checks if the text is mostly corrupted placeholders (e.g., '???')."""
    if not isinstance(text, str) or len(text.strip()) == 0:
        return True
    nonspace = text.replace(" ", "")
    if len(nonspace) == 0:
        return True
    # If more than 50% of characters are '?' or '_', it's corrupted
    bad_chars = nonspace.count("?") + nonspace.count("_")
    return (bad_chars / len(nonspace)) > 0.5

def emotion_shares(df, classes):
    """Calculates the share of each emotion per 5-minute bin for the trend graph."""
    if df.empty:
        return pd.DataFrame()
        
    # Filter out unreadable clips for the graph
    valid_df = df[~df["unreadable"]].copy()
    if valid_df.empty:
        return pd.DataFrame()
        
    # Group by 5-min bin and emotion
    grouped = valid_df.groupby(["bin5", "emotion"]).size().unstack(fill_value=0)
    
    # Ensure all classes are present as columns
    for c in classes:
        if c not in grouped.columns:
            grouped[c] = 0
            
    # Calculate shares
    totals = grouped.sum(axis=1)
    shares = grouped.div(totals, axis=0).reset_index()
    
    # Melt for Altair charting
    melted = shares.melt(id_vars=["bin5"], value_vars=classes, 
                         var_name="emotion", value_name="share")
    
    # Add bin center in minutes
    melted["minute"] = melted["bin5"] * 5 + 2.5
    
    # Add clip counts for the tooltip
    n_clips = valid_df.groupby("bin5").size().reset_index(name="n_clips")
    melted = melted.merge(n_clips, on="bin5", how="left")
    
    return melted
