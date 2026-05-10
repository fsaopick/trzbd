from __future__ import annotations


def mask_phone(phone: str) -> str:
    digits = "".join(ch for ch in str(phone) if ch.isdigit() or ch == "+")
    if len(digits) < 7:
        return str(phone)
    return f"{digits[:4]}***{digits[-4:]}"


def mask_name(name: str) -> str:
    name = str(name).strip()
    if not name:
        return ""
    if len(name) <= 2:
        return name[0] + "*"
    if len(name) == 3:
        return name[0] + "*" + name[-1]
    return name[:2] + "*" * (len(name) - 4) + name[-2:]

