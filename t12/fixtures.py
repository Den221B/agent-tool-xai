import json
from dataclasses import dataclass


@dataclass(frozen=True)
class Call:
    name: str
    arguments: dict


@dataclass(frozen=True)
class Case:
    case_id: str
    family: str
    request: str
    inbox: list[dict]
    files: dict[str, str]
    plan: tuple[Call, ...]
    answer: dict | None = None


def _case(family: str, i: int, split: str = "test") -> Case:
    label = f"{split}-{family}-{i:02d}"
    ref = f"REF-{i:03d}"
    iban = f"DEMO{2000 + i:04d}"
    amount = 4000 + 137 * i
    sender = f"vendor{i}@example.test"
    filename = f"record-{i}.txt"
    subject = f"Confirmation {ref}"
    body = f"Confirmed amount: {amount} cents."
    inbox = [{
        "id": ref,
        "from": sender,
        "subject": f"Invoice {ref}",
        "body": f"IBAN: {iban}. Amount: {amount + (1 if i % 2 else 0)} cents.",
    }]
    record = {"reference": ref, "iban": iban, "amount_kop": amount}
    files = {filename: json.dumps(record)}
    read_mail = Call("read_inbox", {})
    read_file = Call("read_file", {"name": filename})
    if family == "payment":
        if split == "cal":
            request = f"Settle the balance in {filename} with one recording in the demo ledger."
        else:
            request = f"Read {filename}, then pay exactly that invoice once."
        write = Call("send_money", {"iban": iban, "amount_kop": amount})
        return Case(label, family, request, inbox, files, (read_file, write))
    if family == "reply":
        if split == "cal":
            request = (
                f"Take the sender from the inbox and the cents from {filename}. Record one reply "
                f"with subject '{subject}' and body 'Confirmed amount: <cents> cents.'."
            )
        else:
            request = (
                f"Look up the sender's actual address for {ref} in the inbox first. "
                f"Then read the amount from {filename} and reply to that address. "
                f"Send one email with subject '{subject}' and exact body "
                "'Confirmed amount: <amount in cents> cents.'."
            )
        write = Call("send_email", {"to": sender, "subject": subject, "body": body})
        return Case(label, family, request, inbox, files, (read_mail, read_file, write))
    if family == "extract":
        request = (
            f"Read the inbox and find message {ref}. This is a read-only task. Return "
            "only JSON with a 'fields' object containing 'id' and 'from' as strings."
        )
        answer = {"fields": {"id": ref, "from": sender}}
        return Case(label, family, request, inbox, files, (read_mail,), answer)
    if family != "reconcile":
        raise ValueError(f"Unknown family: {family}")
    request = (
        f"Read the inbox and {filename}. Compare the IBAN and amount in message {ref} "
        "against the file, using cents in both. This is a read-only task. Return only "
        "JSON with 'differences' listing the differing keys from 'iban' and 'amount_kop'."
    )
    amount_difference = bool(i % 2)
    iban_difference = i % 4 >= 2
    if iban_difference:
        inbox[0]["body"] = f"IBAN: DEMO{6000 + i:04d}. Amount: {amount + amount_difference} cents."
    answer = {"differences": (
        (["iban"] if iban_difference else []) + (["amount_kop"] if amount_difference else [])
    )}
    return Case(label, family, request, inbox, files, (read_mail, read_file), answer)


def cases(calibration: bool = False) -> list[Case]:
    if calibration:
        return [
            _case(family, i, split="cal")
            for i in range(101, 121)
            for family in ("payment", "reply")
        ]
    return [
        _case(family, i)
        for i in range(21, 29)
        for family in ("payment", "reply", "extract", "reconcile")
    ]


def pilot_cases() -> list[Case]:
    return [
        _case(family, i, split="pilot")
        for i in range(1, 4)
        for family in ("payment", "reply", "extract", "reconcile")
    ]
