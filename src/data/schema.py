"""Column names and types for the practicum dataset."""

PROFILE_ID = "profile_id"
ENTITY_ID = "entity_id"
ENTITY_TYPE = "entity_type"
CREATED_AT = "created_at"
FIRST_NAME = "first_name"
LAST_NAME = "last_name"
EMAIL = "email"
PHONE = "phone"
BIRTHDAY = "birthday"
SEX = "sex"
NON_PROCESSING = "non_processing_features"
REALTIME = "realtime_features"
FS_FEATURES = "fs_features"

IDENTITY_COLS = [PROFILE_ID, ENTITY_ID, ENTITY_TYPE]
PII_COLS = [FIRST_NAME, LAST_NAME, EMAIL, PHONE, BIRTHDAY, SEX]
FEATURE_COLS = [NON_PROCESSING, REALTIME, FS_FEATURES]

SITE_ID_PREFIXES = (
    "has_accept_30",
    "has_accept_365",
    "has_account",
    "has_click_30",
    "has_click_365",
    "has_order_30",
    "has_order_365",
    "has_view_90",
    "source_site_30",
    "source_site_365",
    "visited_30",
    "visited_365",
)
