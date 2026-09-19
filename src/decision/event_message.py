class EventMessage:
    """
    Converts detected semantic changes into a human-readable message.
    """

    def generate(self, changes):
        messages = []

        for object_type, position in changes["added"]:
            messages.append(
                f"{object_type} detected on the {position}."
            )

        for object_type, position in changes["removed"]:
            messages.append(
                f"{object_type} is no longer detected on the {position}."
            )

        return " ".join(messages)