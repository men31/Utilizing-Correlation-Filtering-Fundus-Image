from msri_screening.datasets import Background_dataset, IDRiD_dataset
from msri_screening.template_creation import TemplateCreationGridSearch


def main():
    standard_size = (1280, 1280)
    dataset = IDRiD_dataset(train=True, resize_shape=standard_size)
    od_dataset = IDRiD_dataset(train=True, resize_shape=standard_size, return_type="od")
    m_dataset = IDRiD_dataset(train=True, resize_shape=standard_size, return_type="m")

    template_gs = TemplateCreationGridSearch(
        min_size=200,
        max_size=250,
        step_size=50,
        min_sample=10,
        max_sample=20,
        step_sample=5,
    )

    template_gs(od_dataset, template_dir="Optimal_templates_OD")


if __name__ == "__main__":
    main()
