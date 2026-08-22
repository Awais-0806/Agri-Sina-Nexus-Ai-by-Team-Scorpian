# Utility functions (currently not used, but available for future)
def clean_phone_number(phone: str) -> str:
    # Remove spaces and non-numeric characters
    return ''.join(filter(str.isdigit, phone))