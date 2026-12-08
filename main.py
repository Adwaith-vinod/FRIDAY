from config.settings import (
    initialize_directories,
    configure_environment
)


def main():

    print("FRIDAY initialization started...")

    initialize_directories()

    configure_environment()

    print("Project directories initialized.")

    print("Environment configured.")

    print("At your service, boss.")


if __name__ == "__main__":
    main()